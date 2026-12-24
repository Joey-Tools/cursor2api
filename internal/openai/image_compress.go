package openai

import (
	"bytes"
	"encoding/base64"
	"encoding/binary"
	"image"
	"image/color"
	"image/jpeg"
	"math"
	"strings"

	"github.com/Joey-Tools/cursor2api/pkg/cursor"
)

const (
	// Images smaller than this base64 size are kept lossless unless the aggregate
	// request budget forces progressive compression across all images.
	perImageCompressThresholdB64 = 2 << 20 // ~1.5 MiB decoded
	// Upper bound on decoded pixel count (50 MP, ~200 MiB RGBA) to guard against
	// PNG/GIF decompression bombs before calling image.Decode.
	maxDecodePixels    = 50_000_000
	maxDecodeDimension = 32_768
)

type compressStep struct {
	maxDim  int
	quality int
}

var imageCompressLadder = []compressStep{
	{maxDim: 1600, quality: 82},
	{maxDim: 1280, quality: 70},
	{maxDim: 1024, quality: 55},
}

// compressImagesForBudget transparently downscales and JPEG-reencodes oversized
// decodable images (PNG/JPEG/GIF) so real-world high-DPI screenshots comfortably
// fit inside Cursor's single-frame Connect budget. Small images within budget are
// left completely untouched (lossless). Non-decodable or WebP payloads are left
// unchanged so callers can decide whether to evict historical items or reject.
func compressImagesForBudget(images []cursor.ImageAttachment, budgetB64 int) ([]cursor.ImageAttachment, bool) {
	if len(images) == 0 {
		return images, false
	}
	out := make([]cursor.ImageAttachment, len(images))
	copy(out, images)

	changed := false
	// Pass 1: compress individually oversized images (> 2 MiB base64) at high quality.
	for i := range out {
		if len(out[i].DataBase64) > perImageCompressThresholdB64 {
			if shrunk, ok := tryCompressImage(out[i], imageCompressLadder[0].maxDim, imageCompressLadder[0].quality); ok {
				out[i] = shrunk
				changed = true
			}
		}
	}

	if budgetB64 <= 0 || totalImageBase64Bytes(out) <= budgetB64 {
		return out, changed
	}

	// Pass 2: aggregate still exceeds budget — walk the progressive ladder across
	// all decodable images until aggregate base64 fits inside budgetB64.
	for _, step := range imageCompressLadder {
		for i := range out {
			if shrunk, ok := tryCompressImage(out[i], step.maxDim, step.quality); ok {
				out[i] = shrunk
				changed = true
			}
		}
		if totalImageBase64Bytes(out) <= budgetB64 {
			break
		}
	}
	return out, changed
}

func totalImageBase64Bytes(images []cursor.ImageAttachment) int {
	total := 0
	for _, img := range images {
		total += len(img.DataBase64)
	}
	return total
}

func tryCompressImage(att cursor.ImageAttachment, maxDim, jpegQuality int) (cursor.ImageAttachment, bool) {
	// Go's standard library decodes PNG, JPEG, and GIF; skip WebP gracefully.
	if strings.EqualFold(att.MimeType, "image/webp") {
		return att, false
	}
	raw, err := base64.StdEncoding.DecodeString(att.DataBase64)
	if err != nil || len(raw) == 0 {
		return att, false
	}
	cfg, _, err := image.DecodeConfig(bytes.NewReader(raw))
	if err != nil || cfg.Width <= 0 || cfg.Height <= 0 {
		return att, false
	}
	if cfg.Width > maxDecodeDimension || cfg.Height > maxDecodeDimension || int64(cfg.Width)*int64(cfg.Height) > maxDecodePixels {
		return att, false
	}

	src, format, err := image.Decode(bytes.NewReader(raw))
	if err != nil {
		return att, false
	}

	flat := flattenAlphaToWhite(src)
	if format == "jpeg" {
		if orient := readJPEGExifOrientation(raw); orient >= 2 && orient <= 8 {
			flat = applyExifOrientation(flat, orient)
		}
	}

	curW, curH := flat.Bounds().Dx(), flat.Bounds().Dy()
	dstW, dstH := fitDimensions(curW, curH, maxDim)
	var rendered image.Image = flat
	if dstW < curW || dstH < curH {
		rendered = resizeFlatBilinear(flat, dstW, dstH)
	}

	var buf bytes.Buffer
	if err := jpeg.Encode(&buf, rendered, &jpeg.Options{Quality: jpegQuality}); err != nil {
		return att, false
	}
	encodedB64 := base64.StdEncoding.EncodeToString(buf.Bytes())
	if len(encodedB64) >= len(att.DataBase64) {
		return att, false
	}
	return cursor.ImageAttachment{
		DataBase64: encodedB64,
		MimeType:   "image/jpeg",
		Width:      dstW,
		Height:     dstH,
		Filename:   replaceExtJPEG(att.Filename),
	}, true
}

// readJPEGExifOrientation scans JPEG APP1 segments for an Exif TIFF header and
// returns IFD0 Orientation (tag 0x0112) in [1..8], or 1 if absent/unreadable.
func readJPEGExifOrientation(data []byte) int {
	if len(data) < 4 || data[0] != 0xFF || data[1] != 0xD8 {
		return 1
	}
	pos := 2
	for pos+4 <= len(data) {
		if data[pos] != 0xFF {
			return 1
		}
		for pos < len(data) && data[pos] == 0xFF {
			pos++
		}
		if pos >= len(data) {
			return 1
		}
		marker := data[pos]
		pos++
		// SOS (0xDA) or EOI (0xD9) ends header metadata.
		if marker == 0xDA || marker == 0xD9 {
			return 1
		}
		// Standalone markers without length.
		if (marker >= 0xD0 && marker <= 0xD7) || marker == 0x01 {
			continue
		}
		if pos+2 > len(data) {
			return 1
		}
		segLen := int(binary.BigEndian.Uint16(data[pos : pos+2]))
		if segLen < 2 || pos+segLen > len(data) {
			return 1
		}
		seg := data[pos+2 : pos+segLen]
		pos += segLen

		if marker == 0xE1 && len(seg) >= 14 && string(seg[:6]) == "Exif\x00\x00" {
			if orient := parseTIFFOrientation(seg[6:]); orient >= 1 && orient <= 8 {
				return orient
			}
		}
	}
	return 1
}

func parseTIFFOrientation(tiff []byte) int {
	if len(tiff) < 8 {
		return 1
	}
	var bo binary.ByteOrder
	switch string(tiff[:2]) {
	case "II":
		bo = binary.LittleEndian
	case "MM":
		bo = binary.BigEndian
	default:
		return 1
	}
	if bo.Uint16(tiff[2:4]) != 0x002A {
		return 1
	}
	ifdOff := int(bo.Uint32(tiff[4:8]))
	if ifdOff < 8 || ifdOff+2 > len(tiff) {
		return 1
	}
	count := int(bo.Uint16(tiff[ifdOff : ifdOff+2]))
	entryPos := ifdOff + 2
	for i := 0; i < count; i++ {
		if entryPos+12 > len(tiff) {
			break
		}
		tag := bo.Uint16(tiff[entryPos : entryPos+2])
		typ := bo.Uint16(tiff[entryPos+2 : entryPos+4])
		cnt := bo.Uint32(tiff[entryPos+4 : entryPos+8])
		if tag == 0x0112 && typ == 3 && cnt >= 1 {
			val := int(bo.Uint16(tiff[entryPos+8 : entryPos+10]))
			if val >= 1 && val <= 8 {
				return val
			}
			return 1
		}
		entryPos += 12
	}
	return 1
}

// applyExifOrientation transforms an opaque RGBA image according to EXIF Orientation (2..8).
func applyExifOrientation(src *image.RGBA, orientation int) *image.RGBA {
	w, h := src.Bounds().Dx(), src.Bounds().Dy()
	dstW, dstH := w, h
	if orientation >= 5 && orientation <= 8 {
		dstW, dstH = h, w
	}
	dst := image.NewRGBA(image.Rect(0, 0, dstW, dstH))
	for y := 0; y < h; y++ {
		for x := 0; x < w; x++ {
			var dx, dy int
			switch orientation {
			case 2: // flip horizontal
				dx, dy = w-1-x, y
			case 3: // rotate 180
				dx, dy = w-1-x, h-1-y
			case 4: // flip vertical
				dx, dy = x, h-1-y
			case 5: // transpose
				dx, dy = y, x
			case 6: // rotate 90 CW
				dx, dy = h-1-y, x
			case 7: // transverse
				dx, dy = h-1-y, w-1-x
			case 8: // rotate 270 CW (90 CCW)
				dx, dy = y, w-1-x
			default:
				dx, dy = x, y
			}
			si := y*src.Stride + x*4
			di := dy*dst.Stride + dx*4
			copy(dst.Pix[di:di+4], src.Pix[si:si+4])
		}
	}
	return dst
}

func fitDimensions(w, h, maxDim int) (int, int) {
	if maxDim <= 0 || (w <= maxDim && h <= maxDim) {
		return w, h
	}
	if w >= h {
		scale := float64(maxDim) / float64(w)
		nh := max(1, int(math.Round(float64(h)*scale)))
		return maxDim, nh
	}
	scale := float64(maxDim) / float64(h)
	nw := max(1, int(math.Round(float64(w)*scale)))
	return nw, maxDim
}

// flattenAlphaToWhite composites src onto an opaque white RGBA canvas so PNG/GIF
// transparency encodes cleanly to JPEG without black fringes.
func flattenAlphaToWhite(src image.Image) *image.RGBA {
	sb := src.Bounds()
	w, h := sb.Dx(), sb.Dy()
	dst := image.NewRGBA(image.Rect(0, 0, w, h))

	switch img := src.(type) {
	case *image.RGBA:
		for y := 0; y < h; y++ {
			sRow := (sb.Min.Y + y - img.Rect.Min.Y) * img.Stride
			dRow := y * dst.Stride
			sOff := sRow + (sb.Min.X-img.Rect.Min.X)*4
			for x := 0; x < w; x++ {
				si := sOff + x*4
				di := dRow + x*4
				a := uint32(img.Pix[si+3])
				if a == 255 {
					dst.Pix[di+0] = img.Pix[si+0]
					dst.Pix[di+1] = img.Pix[si+1]
					dst.Pix[di+2] = img.Pix[si+2]
					dst.Pix[di+3] = 255
				} else {
					invA := 255 - a
					dst.Pix[di+0] = uint8(min(255, uint32(img.Pix[si+0])+invA))
					dst.Pix[di+1] = uint8(min(255, uint32(img.Pix[si+1])+invA))
					dst.Pix[di+2] = uint8(min(255, uint32(img.Pix[si+2])+invA))
					dst.Pix[di+3] = 255
				}
			}
		}
		return dst
	case *image.NRGBA:
		for y := 0; y < h; y++ {
			sRow := (sb.Min.Y + y - img.Rect.Min.Y) * img.Stride
			dRow := y * dst.Stride
			sOff := sRow + (sb.Min.X-img.Rect.Min.X)*4
			for x := 0; x < w; x++ {
				si := sOff + x*4
				di := dRow + x*4
				a := uint32(img.Pix[si+3])
				if a == 255 {
					dst.Pix[di+0] = img.Pix[si+0]
					dst.Pix[di+1] = img.Pix[si+1]
					dst.Pix[di+2] = img.Pix[si+2]
					dst.Pix[di+3] = 255
				} else {
					invA := 255 - a
					dst.Pix[di+0] = uint8((uint32(img.Pix[si+0])*a + 255*invA + 127) / 255)
					dst.Pix[di+1] = uint8((uint32(img.Pix[si+1])*a + 255*invA + 127) / 255)
					dst.Pix[di+2] = uint8((uint32(img.Pix[si+2])*a + 255*invA + 127) / 255)
					dst.Pix[di+3] = 255
				}
			}
		}
		return dst
	}

	for y := 0; y < h; y++ {
		for x := 0; x < w; x++ {
			dst.SetRGBA(x, y, compositeWhite(src.At(sb.Min.X+x, sb.Min.Y+y)))
		}
	}
	return dst
}

// resizeFlatBilinear resamples an already alpha-flattened RGBA image to (dstW, dstH).
func resizeFlatBilinear(flat *image.RGBA, dstW, dstH int) *image.RGBA {
	sb := flat.Bounds()
	srcW, srcH := sb.Dx(), sb.Dy()
	dst := image.NewRGBA(image.Rect(0, 0, dstW, dstH))
	if srcW <= 0 || srcH <= 0 || dstW <= 0 || dstH <= 0 {
		return dst
	}

	stride := flat.Stride
	pix := flat.Pix

	xScale := float64(srcW) / float64(dstW)
	yScale := float64(srcH) / float64(dstH)

	for y := 0; y < dstH; y++ {
		sy := (float64(y)+0.5)*yScale - 0.5
		if sy < 0 {
			sy = 0
		}
		y0 := int(sy)
		y1 := y0 + 1
		if y0 >= srcH-1 {
			y0 = srcH - 1
			y1 = srcH - 1
		}
		wy := sy - float64(y0)
		wy0 := 1.0 - wy

		row0 := y0 * stride
		row1 := y1 * stride
		dstRow := y * dst.Stride

		for x := 0; x < dstW; x++ {
			sx := (float64(x)+0.5)*xScale - 0.5
			if sx < 0 {
				sx = 0
			}
			x0 := int(sx)
			x1 := x0 + 1
			if x0 >= srcW-1 {
				x0 = srcW - 1
				x1 = srcW - 1
			}
			wx := sx - float64(x0)
			wx0 := 1.0 - wx

			w00 := wx0 * wy0
			w10 := wx * wy0
			w01 := wx0 * wy
			w11 := wx * wy

			i00 := row0 + x0*4
			i10 := row0 + x1*4
			i01 := row1 + x0*4
			i11 := row1 + x1*4

			di := dstRow + x*4
			dst.Pix[di+0] = clampUint8(float64(pix[i00+0])*w00 + float64(pix[i10+0])*w10 + float64(pix[i01+0])*w01 + float64(pix[i11+0])*w11)
			dst.Pix[di+1] = clampUint8(float64(pix[i00+1])*w00 + float64(pix[i10+1])*w10 + float64(pix[i01+1])*w01 + float64(pix[i11+1])*w11)
			dst.Pix[di+2] = clampUint8(float64(pix[i00+2])*w00 + float64(pix[i10+2])*w10 + float64(pix[i01+2])*w01 + float64(pix[i11+2])*w11)
			dst.Pix[di+3] = 255
		}
	}
	return dst
}

func compositeWhite(c color.Color) color.RGBA {
	r, g, b, a := c.RGBA()
	if a == 0xffff {
		return color.RGBA{R: uint8(r >> 8), G: uint8(g >> 8), B: uint8(b >> 8), A: 255}
	}
	// Pre-multiplied RGBA in [0, 0xffff]: out = src + white * (1 - alpha)
	invA := 0xffff - a
	return color.RGBA{
		R: uint8((r + invA) >> 8),
		G: uint8((g + invA) >> 8),
		B: uint8((b + invA) >> 8),
		A: 255,
	}
}

func clampUint8(v float64) uint8 {
	if v <= 0 {
		return 0
	}
	if v >= 255 {
		return 255
	}
	return uint8(v + 0.5)
}

func replaceExtJPEG(filename string) string {
	if filename == "" {
		return ""
	}
	if dot := strings.LastIndexByte(filename, '.'); dot >= 0 {
		return filename[:dot] + ".jpg"
	}
	return filename + ".jpg"
}
