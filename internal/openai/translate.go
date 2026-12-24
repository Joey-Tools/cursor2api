package openai

import (
	"bytes"
	"crypto/sha256"
	"encoding/base64"
	"encoding/binary"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"image"
	_ "image/gif"
	_ "image/jpeg"
	_ "image/png"
	"strings"

	"github.com/Joey-Tools/cursor2api/pkg/cursor"
)

const (
	// Keep aggregate base64 image payloads plus prompt/tools comfortably within cursor.MaxConnectFrameBytes (32 MiB).
	maxRawImageBytesPerItem      = 32 << 20 // 32 MiB decoded input cap before optional auto-compression
	maxImageBytesPerItem         = 18 << 20 // 18 MiB decoded (~24 MiB base64) after optional auto-compression
	maxAggregateImageBase64Bytes = 24 << 20 // 24 MiB total base64 across all images in a single upstream frame
	maxRequestFrameBudgetBytes   = cursor.MaxConnectFrameBytes - (1 << 20)
	maxImagesPerRequest          = 16
	// Allow larger incoming OpenAI HTTP request bodies (e.g. long multi-turn vision sessions
	// carrying historical screenshots) while still strictly bounding every upstream Connect frame.
	maxIncomingRequestBodyBytes = 128 << 20
)

type contentPart struct {
	Type     string          `json:"type"`
	Text     string          `json:"text,omitempty"`
	ImageURL json.RawMessage `json:"image_url,omitempty"`
}

// ExtractMessageContent extracts plain text and any inline base64 data-URI images
// from an OpenAI message content field (null, JSON string, or array of content parts).
func ExtractMessageContent(raw json.RawMessage) (string, []cursor.ImageAttachment, error) {
	trimmed := strings.TrimSpace(string(raw))
	if trimmed == "" || trimmed == "null" {
		return "", nil, nil
	}
	var s string
	if json.Unmarshal(raw, &s) == nil {
		return s, nil, nil
	}
	var parts []contentPart
	if json.Unmarshal(raw, &parts) == nil {
		var b strings.Builder
		var images []cursor.ImageAttachment
		for _, p := range parts {
			switch p.Type {
			case "text", "input_text", "output_text":
				if p.Text != "" {
					if b.Len() > 0 {
						b.WriteString("\n")
					}
					b.WriteString(p.Text)
				}
			case "image_url", "input_image":
				urlStr, err := extractImageURLString(p.ImageURL)
				if err != nil {
					return "", nil, err
				}
				img, err := parseDataURIImage(urlStr)
				if err != nil {
					return "", nil, err
				}
				images = append(images, img)
			}
		}
		return b.String(), images, nil
	}
	return trimmed, nil, nil
}

// ExtractMessageText extracts plain text from an OpenAI message content field.
func ExtractMessageText(raw json.RawMessage) string {
	txt, _, err := ExtractMessageContent(raw)
	if err != nil {
		return strings.TrimSpace(string(raw))
	}
	return txt
}

func extractImageURLString(raw json.RawMessage) (string, error) {
	trimmed := strings.TrimSpace(string(raw))
	if trimmed == "" || trimmed == "null" {
		return "", fmt.Errorf("image_url part is missing url")
	}
	var direct string
	if json.Unmarshal(raw, &direct) == nil {
		return strings.TrimSpace(direct), nil
	}
	var obj struct {
		URL string `json:"url"`
	}
	if err := json.Unmarshal(raw, &obj); err != nil {
		return "", fmt.Errorf("invalid image_url object: %w", err)
	}
	return strings.TrimSpace(obj.URL), nil
}

func parseDataURIImage(uri string) (cursor.ImageAttachment, error) {
	if uri == "" {
		return cursor.ImageAttachment{}, fmt.Errorf("image_url.url must not be empty")
	}
	if !strings.HasPrefix(uri, "data:") {
		return cursor.ImageAttachment{}, fmt.Errorf("only base64 data:image/{png,jpeg,gif,webp} URIs are supported for image_url (remote URLs are disabled)")
	}
	comma := strings.IndexByte(uri, ',')
	if comma < 0 {
		return cursor.ImageAttachment{}, fmt.Errorf("invalid data URI in image_url: missing comma separator")
	}
	meta := uri[len("data:"):comma]
	b64Payload := strings.TrimSpace(uri[comma+1:])

	metaParts := strings.Split(meta, ";")
	mimeType := strings.ToLower(strings.TrimSpace(metaParts[0]))
	if mimeType == "image/jpg" {
		mimeType = "image/jpeg"
	}
	switch mimeType {
	case "image/png", "image/jpeg", "image/gif", "image/webp":
	default:
		return cursor.ImageAttachment{}, fmt.Errorf("unsupported image MIME type %q (allowed: image/png, image/jpeg, image/gif, image/webp)", mimeType)
	}
	isBase64 := false
	for _, flag := range metaParts[1:] {
		if strings.EqualFold(strings.TrimSpace(flag), "base64") {
			isBase64 = true
			break
		}
	}
	if !isBase64 {
		return cursor.ImageAttachment{}, fmt.Errorf("image_url data URI must be base64-encoded")
	}
	if b64Payload == "" {
		return cursor.ImageAttachment{}, fmt.Errorf("image_url base64 payload is empty")
	}

	// Strip optional whitespace inside base64 payload before decoding.
	cleanB64 := strings.Map(func(r rune) rune {
		if r == '\n' || r == '\r' || r == ' ' || r == '\t' {
			return -1
		}
		return r
	}, b64Payload)

	if base64.StdEncoding.DecodedLen(len(cleanB64)) > maxRawImageBytesPerItem+4 {
		return cursor.ImageAttachment{}, fmt.Errorf("image exceeds maximum decoded size of %d bytes", maxImageBytesPerItem)
	}
	decoded, err := base64.StdEncoding.DecodeString(cleanB64)
	if err != nil {
		decoded, err = base64.RawStdEncoding.DecodeString(cleanB64)
		if err != nil {
			return cursor.ImageAttachment{}, fmt.Errorf("invalid base64 image data: %w", err)
		}
	}
	if len(decoded) == 0 {
		return cursor.ImageAttachment{}, fmt.Errorf("decoded image data is empty")
	}
	if len(decoded) > maxRawImageBytesPerItem {
		return cursor.ImageAttachment{}, fmt.Errorf("image exceeds maximum decoded size of %d bytes", maxImageBytesPerItem)
	}

	w, h := decodeImageDimensions(mimeType, decoded)
	att := cursor.ImageAttachment{
		DataBase64: base64.StdEncoding.EncodeToString(decoded),
		MimeType:   mimeType,
		Width:      w,
		Height:     h,
	}
	if len(decoded) > maxImageBytesPerItem {
		compressed, _ := compressImagesForBudget([]cursor.ImageAttachment{att}, maxAggregateImageBase64Bytes)
		att = compressed[0]
		if base64.StdEncoding.DecodedLen(len(att.DataBase64)) > maxImageBytesPerItem+4 {
			return cursor.ImageAttachment{}, fmt.Errorf("image exceeds maximum decoded size of %d bytes", maxImageBytesPerItem)
		}
	}
	return att, nil
}

func decodeImageDimensions(mimeType string, data []byte) (int, int) {
	if mimeType == "image/webp" {
		return decodeWebPDimensions(data)
	}
	cfg, _, err := image.DecodeConfig(bytes.NewReader(data))
	if err != nil {
		return 0, 0
	}
	return cfg.Width, cfg.Height
}

func decodeWebPDimensions(data []byte) (int, int) {
	if len(data) < 30 || string(data[0:4]) != "RIFF" || string(data[8:12]) != "WEBP" {
		return 0, 0
	}
	switch string(data[12:16]) {
	case "VP8X":
		if len(data) >= 30 {
			w := 1 + (int(data[24]) | (int(data[25]) << 8) | (int(data[26]) << 16))
			h := 1 + (int(data[27]) | (int(data[28]) << 8) | (int(data[29]) << 16))
			return w, h
		}
	case "VP8 ":
		if len(data) >= 30 && data[23] == 0x9d && data[24] == 0x01 && data[25] == 0x2a {
			w := int(binary.LittleEndian.Uint16(data[26:28]) & 0x3fff)
			h := int(binary.LittleEndian.Uint16(data[28:30]) & 0x3fff)
			return w, h
		}
	case "VP8L":
		if len(data) >= 25 && data[20] == 0x2f {
			bits := binary.LittleEndian.Uint32(data[21:25])
			w := int(bits&0x3fff) + 1
			h := int((bits>>14)&0x3fff) + 1
			return w, h
		}
	}
	return 0, 0
}

// ExtractTrailingToolResults checks whether messages end with one or more role="tool"
// results responding to a preceding assistant tool_calls turn.
func ExtractTrailingToolResults(messages []ChatMessage) ([]cursor.ToolResult, error) {
	if len(messages) == 0 {
		return nil, nil
	}
	idx := len(messages) - 1
	for idx >= 0 && strings.EqualFold(messages[idx].Role, "tool") {
		idx--
	}
	if idx == len(messages)-1 {
		return nil, nil
	}
	var out []cursor.ToolResult
	totalImages := 0
	for i := idx + 1; i < len(messages); i++ {
		m := messages[i]
		if m.ToolCallID == "" {
			continue
		}
		txt, imgs, err := ExtractMessageContent(m.Content)
		if err != nil {
			return nil, err
		}
		totalImages += len(imgs)
		if totalImages > maxImagesPerRequest {
			return nil, fmt.Errorf("too many images in tool results (max %d)", maxImagesPerRequest)
		}
		if len(imgs) > 0 {
			textLen := jsonEncodedLen(txt)
			imgBudget := min(maxAggregateImageBase64Bytes, max(0, maxRequestFrameBudgetBytes-textLen))
			imgs, _ = compressImagesForBudget(imgs, imgBudget)
		}
		out = append(out, cursor.ToolResult{
			ToolCallID: m.ToolCallID,
			Content:    txt,
			Images:     imgs,
			IsError:    m.IsError,
		})
	}
	totalImageB64 := 0
	for _, r := range out {
		for _, img := range r.Images {
			totalImageB64 += len(img.DataBase64)
		}
		if totalImageB64 > maxAggregateImageBase64Bytes || jsonEncodedLen(r.Content)+totalImageB64 > maxRequestFrameBudgetBytes {
			return nil, fmt.Errorf("aggregate tool result payload exceeds %d-byte upstream frame budget", maxRequestFrameBudgetBytes)
		}
	}
	return out, nil
}

// BuildCursorTools converts OpenAI function tool declarations into Cursor McpToolDefinitions.
func BuildCursorTools(tools []Tool) []cursor.McpToolDefinition {
	if len(tools) == 0 {
		return nil
	}
	out := make([]cursor.McpToolDefinition, 0, len(tools))
	for _, t := range tools {
		if t.Type != "" && t.Type != "function" {
			continue
		}
		name := strings.TrimSpace(t.Function.Name)
		if name == "" {
			continue
		}
		schemaJSON := `{"type":"object","properties":{}}`
		if trimmed := strings.TrimSpace(string(t.Function.Parameters)); trimmed != "" && trimmed != "null" {
			schemaJSON = trimmed
		}
		out = append(out, cursor.McpToolDefinition{
			Name:               cursor.DefaultMCPServerID + "-" + name,
			ProviderIdentifier: cursor.DefaultMCPServerID,
			ToolName:           name,
			Description:        t.Function.Description,
			InputSchemaJSON:    schemaJSON,
		})
	}
	return out
}

// ToolChoiceDirective represents a validated OpenAI tool_choice parameter.
type ToolChoiceDirective struct {
	Mode         string // "auto", "none", "required", "function"
	FunctionName string
}

// ParseToolChoice validates and normalizes an OpenAI tool_choice value.
func ParseToolChoice(raw any) (ToolChoiceDirective, error) {
	if raw == nil {
		return ToolChoiceDirective{Mode: "auto"}, nil
	}
	switch v := raw.(type) {
	case string:
		switch strings.ToLower(strings.TrimSpace(v)) {
		case "", "auto", "validated":
			// GitHub Copilot CLI/Desktop sends Gemini's "validated" mode as tool_choice
			// for Gemini models; treat it equivalently to "auto".
			return ToolChoiceDirective{Mode: "auto"}, nil
		case "none":
			return ToolChoiceDirective{Mode: "none"}, nil
		case "required":
			return ToolChoiceDirective{Mode: "required"}, nil
		default:
			return ToolChoiceDirective{}, fmt.Errorf("unsupported tool_choice string %q", v)
		}
	case map[string]any:
		t, _ := v["type"].(string)
		if t != "function" {
			return ToolChoiceDirective{}, fmt.Errorf("unsupported tool_choice type %q", t)
		}
		fnObj, ok := v["function"].(map[string]any)
		if !ok {
			return ToolChoiceDirective{}, fmt.Errorf("tool_choice.function must be an object with name")
		}
		name, _ := fnObj["name"].(string)
		name = strings.TrimSpace(name)
		if name == "" {
			return ToolChoiceDirective{}, fmt.Errorf("tool_choice.function.name must not be empty")
		}
		return ToolChoiceDirective{Mode: "function", FunctionName: name}, nil
	default:
		return ToolChoiceDirective{}, fmt.Errorf("unsupported tool_choice value")
	}
}

// ApplyToolChoice filters Cursor tools according to tool_choice and returns an
// optional extra prompt constraint when the client requires a tool call.
func ApplyToolChoice(tools []cursor.McpToolDefinition, directive ToolChoiceDirective) ([]cursor.McpToolDefinition, string, error) {
	switch directive.Mode {
	case "", "auto":
		return tools, "", nil
	case "none":
		return nil, "", nil
	case "required":
		if len(tools) == 0 {
			return nil, "", fmt.Errorf("tool_choice=\"required\" requires at least one tool")
		}
		return tools, "You MUST invoke at least one of the registered MCP tools before providing a final text response.", nil
	case "function":
		for _, t := range tools {
			if t.ToolName == directive.FunctionName {
				return []cursor.McpToolDefinition{t},
					fmt.Sprintf("You MUST invoke the registered MCP tool %q before providing a final text response.", directive.FunctionName),
					nil
			}
		}
		return nil, "", fmt.Errorf("tool_choice requested unknown tool %q", directive.FunctionName)
	default:
		return nil, "", fmt.Errorf("unsupported tool_choice mode %q", directive.Mode)
	}
}

// BuildSystemPrompt extracts and validates OpenAI system/developer messages and
// appends the MCP tool execution rule without decoding conversation history images.
func BuildSystemPrompt(messages []ChatMessage, cursorTools []cursor.McpToolDefinition, extraToolInstruction ...string) (string, []ChatMessage, error) {
	var sysParts []string
	var convParts []ChatMessage

	for _, m := range messages {
		role := strings.ToLower(strings.TrimSpace(m.Role))
		if role == "system" || role == "developer" {
			txt, sysImgs, parseErr := ExtractMessageContent(m.Content)
			if parseErr != nil {
				return "", nil, parseErr
			}
			if len(sysImgs) > 0 {
				return "", nil, fmt.Errorf("images are not supported in %s messages", role)
			}
			if trimmed := strings.TrimSpace(txt); trimmed != "" {
				sysParts = append(sysParts, trimmed)
			}
			continue
		}
		convParts = append(convParts, m)
	}

	if len(cursorTools) > 0 {
		names := make([]string, 0, len(cursorTools))
		for _, t := range cursorTools {
			names = append(names, t.ToolName)
		}
		rule := fmt.Sprintf(
			"CRITICAL TOOL EXECUTION RULE: Built-in Cursor tools (shell, read, write, edit, delete, grep, ls, glob, fetch) are DISABLED in this environment. "+
				"Whenever you need to invoke a tool, you MUST ONLY call the registered MCP tools under server '%s' (%s).",
			cursor.DefaultMCPServerID,
			strings.Join(names, ", "),
		)
		if len(extraToolInstruction) > 0 && strings.TrimSpace(extraToolInstruction[0]) != "" {
			rule += " " + strings.TrimSpace(extraToolInstruction[0])
		}
		sysParts = append(sysParts, rule)
	}

	return strings.Join(sysParts, "\n\n"), convParts, nil
}

type parsedTurn struct {
	msg    ChatMessage
	role   string
	text   string
	images []cursor.ImageAttachment
}

type imageSlot struct {
	turnIdx int
	imgIdx  int
	img     cursor.ImageAttachment
	dropped bool
}

// BuildPrompts separates OpenAI system/developer messages (plus tool execution rule)
// from the user/conversation prompt text and collects validated inline images.
// Oversized decodable screenshots are transparently downscaled/JPEG-compressed to fit
// within Cursor's Connect frame budget; in multi-turn histories that still exceed the
// image count or frame budget, the oldest historical images are gracefully omitted so
// long vision sessions never permanently wedge with HTTP 400.
func BuildPrompts(messages []ChatMessage, cursorTools []cursor.McpToolDefinition, extraToolInstruction ...string) (systemPrompt string, userPrompt string, images []cursor.ImageAttachment, err error) {
	systemPrompt, convParts, err := BuildSystemPrompt(messages, cursorTools, extraToolInstruction...)
	if err != nil {
		return "", "", nil, err
	}

	// Single plain user turn: pass cleanly without synthetic transcript tags.
	if len(convParts) == 1 && strings.EqualFold(convParts[0].Role, "user") {
		txt, imgs, parseErr := ExtractMessageContent(convParts[0].Content)
		if parseErr != nil {
			return "", "", nil, parseErr
		}
		if len(imgs) > 0 {
			imgBudget := computeImageBase64Budget(systemPrompt, txt, cursorTools)
			imgs, _ = compressImagesForBudget(imgs, imgBudget)
		}
		if err := validateAggregatePayloadBudget(systemPrompt, txt, imgs, cursorTools); err != nil {
			return "", "", nil, err
		}
		return systemPrompt, txt, imgs, nil
	}

	turns := make([]parsedTurn, 0, len(convParts))
	var slots []imageSlot
	for i, m := range convParts {
		role := strings.ToLower(strings.TrimSpace(m.Role))
		text, imgs, parseErr := ExtractMessageContent(m.Content)
		if parseErr != nil {
			return "", "", nil, parseErr
		}
		turns = append(turns, parsedTurn{
			msg:    m,
			role:   role,
			text:   text,
			images: imgs,
		})
		for j, img := range imgs {
			slots = append(slots, imageSlot{
				turnIdx: i,
				imgIdx:  j,
				img:     img,
			})
		}
	}

	currentTurnStart := findCurrentTurnStart(turns)

	// In multi-turn histories, first bulk-evict excess oldest historical images
	// beyond maxImagesPerRequest in O(N) before running image compression or rendering,
	// avoiding quadratic work on conversations carrying hundreds of historical thumbnails.
	if currentTurnStart > 0 && len(slots) > maxImagesPerRequest {
		excess := len(slots) - maxImagesPerRequest
		for i := range slots {
			if excess <= 0 {
				break
			}
			if !slots[i].dropped && slots[i].turnIdx < currentTurnStart {
				slots[i].dropped = true
				excess--
			}
		}
	}

	// Compress oversized decodable retained images against the available frame budget.
	if len(slots) > 0 {
		rawPrompt := renderMultiTurnPrompt(turns, slots)
		imgBudget := computeImageBase64Budget(systemPrompt, rawPrompt, cursorTools)
		keptIndices := make([]int, 0, len(slots))
		keptImgs := make([]cursor.ImageAttachment, 0, len(slots))
		for i, sl := range slots {
			if !sl.dropped {
				keptIndices = append(keptIndices, i)
				keptImgs = append(keptImgs, sl.img)
			}
		}
		if len(keptImgs) > 0 {
			compressed, _ := compressImagesForBudget(keptImgs, imgBudget)
			for j, idx := range keptIndices {
				slots[idx].img = compressed[j]
			}
		}
	}

	// If a multi-turn conversation still exceeds image base64 or aggregate frame budget
	// after compression, evict oldest historical images using O(N) incremental size accounting.
	if currentTurnStart > 0 && len(slots) > 0 {
		totalB64 := 0
		for _, sl := range slots {
			if !sl.dropped {
				totalB64 += len(sl.img.DataBase64)
			}
		}
		for i := range slots {
			if totalB64 <= maxAggregateImageBase64Bytes {
				break
			}
			if !slots[i].dropped && slots[i].turnIdx < currentTurnStart {
				slots[i].dropped = true
				totalB64 -= len(slots[i].img.DataBase64)
			}
		}
		// Now at most maxImagesPerRequest (16) retained images remain; reconcile against
		// exact rendered prompt + tools budget in at most a handful of steps.
		for {
			promptCandidate := renderMultiTurnPrompt(turns, slots)
			imgBudget := computeImageBase64Budget(systemPrompt, promptCandidate, cursorTools)
			if totalB64 <= imgBudget {
				break
			}
			evicted := false
			for i := range slots {
				if !slots[i].dropped && slots[i].turnIdx < currentTurnStart {
					slots[i].dropped = true
					totalB64 -= len(slots[i].img.DataBase64)
					evicted = true
					if totalB64 <= imgBudget {
						break
					}
				}
			}
			if !evicted {
				break
			}
		}
	}

	userPrompt = renderMultiTurnPrompt(turns, slots)
	images = collectKeptImages(slots)
	if err := validateAggregatePayloadBudget(systemPrompt, userPrompt, images, cursorTools); err != nil {
		return "", "", nil, err
	}
	return systemPrompt, userPrompt, images, nil
}

func findCurrentTurnStart(turns []parsedTurn) int {
	if len(turns) <= 1 {
		return 0
	}
	lastRole := turns[len(turns)-1].role
	idx := len(turns) - 1
	if lastRole == "user" || lastRole == "tool" {
		for idx > 0 && turns[idx-1].role == lastRole {
			idx--
		}
	}
	return idx
}

func collectKeptImages(slots []imageSlot) []cursor.ImageAttachment {
	var out []cursor.ImageAttachment
	for _, sl := range slots {
		if sl.dropped {
			continue
		}
		img := sl.img
		idx := len(out) + 1
		if img.Filename == "" {
			img.Filename = fmt.Sprintf("image-%d", idx)
		}
		out = append(out, img)
	}
	return out
}

func renderMultiTurnPrompt(turns []parsedTurn, slots []imageSlot) string {
	// Index slots by turnIdx while assigning sequential 1-based numbers to retained images.
	refsByTurn := make([][]string, len(turns))
	keptNum := 0
	for _, sl := range slots {
		if sl.dropped {
			refsByTurn[sl.turnIdx] = append(refsByTurn[sl.turnIdx], "[earlier image omitted due to upstream frame size limit]")
			continue
		}
		keptNum++
		refsByTurn[sl.turnIdx] = append(refsByTurn[sl.turnIdx], fmt.Sprintf("[attached image #%d]", keptNum))
	}

	var b strings.Builder
	for i, t := range turns {
		if i > 0 {
			b.WriteString("\n\n")
		}
		text := t.text
		if len(refsByTurn[i]) > 0 {
			if text != "" {
				text += "\n"
			}
			text += strings.Join(refsByTurn[i], " ")
		}

		switch t.role {
		case "user":
			b.WriteString("<user>\n")
			b.WriteString(text)
			b.WriteString("\n</user>")
		case "assistant":
			b.WriteString("<assistant>\n")
			if text != "" {
				b.WriteString(text)
			}
			for _, tc := range t.msg.ToolCalls {
				if text != "" {
					b.WriteString("\n")
				}
				b.WriteString(fmt.Sprintf("[tool_call id=%s name=%s arguments=%s]", tc.ID, tc.Function.Name, tc.Function.Arguments))
			}
			b.WriteString("\n</assistant>")
		case "tool":
			b.WriteString(fmt.Sprintf("<tool_result tool_call_id=%q>\n", t.msg.ToolCallID))
			b.WriteString(text)
			b.WriteString("\n</tool_result>")
		default:
			b.WriteString(fmt.Sprintf("<%s>\n%s\n</%s>", t.role, text, t.role))
		}
	}
	return b.String()
}

func computeImageBase64Budget(systemPrompt, userPrompt string, tools []cursor.McpToolDefinition) int {
	toolsBytes := 0
	if len(tools) > 0 {
		if raw, err := json.Marshal(tools); err == nil {
			toolsBytes = len(raw) * 2
		}
	}
	nativePromptBytes := jsonEncodedLen(systemPrompt) + jsonEncodedLen(userPrompt)
	embeddedPromptBytes := jsonEncodedLen(cursor.EmbedSystemPrompt(systemPrompt, userPrompt))
	promptBytes := max(nativePromptBytes, embeddedPromptBytes)
	rem := maxRequestFrameBudgetBytes - promptBytes - toolsBytes
	if rem < 0 {
		rem = 0
	}
	if rem > maxAggregateImageBase64Bytes {
		return maxAggregateImageBase64Bytes
	}
	return rem
}

func validateAggregatePayloadBudget(systemPrompt, userPrompt string, images []cursor.ImageAttachment, tools []cursor.McpToolDefinition) error {
	if len(images) > maxImagesPerRequest {
		return fmt.Errorf("too many images in request (max %d)", maxImagesPerRequest)
	}
	totalImageB64 := 0
	for _, img := range images {
		totalImageB64 += len(img.DataBase64)
	}
	if totalImageB64 > maxAggregateImageBase64Bytes {
		return fmt.Errorf("aggregate base64 image size (%d bytes) exceeds maximum %d bytes allowed in a single upstream frame", totalImageB64, maxAggregateImageBase64Bytes)
	}
	toolsBytes := 0
	if len(tools) > 0 {
		if raw, err := json.Marshal(tools); err == nil {
			// Sent in both RequestContext.Tools and AgentRunRequest.McpTools.
			toolsBytes = len(raw) * 2
		}
	}
	// Measure actual JSON-encoded prompt lengths (accounting for HTML/unicode escaping such as '<' -> "\u003c")
	// for both native customSystemPrompt and embedded-fallback representations.
	nativePromptBytes := jsonEncodedLen(systemPrompt) + jsonEncodedLen(userPrompt)
	embeddedPromptBytes := jsonEncodedLen(cursor.EmbedSystemPrompt(systemPrompt, userPrompt))
	promptBytes := max(nativePromptBytes, embeddedPromptBytes)
	estimatedFrame := promptBytes + totalImageB64 + toolsBytes
	if estimatedFrame > maxRequestFrameBudgetBytes {
		return fmt.Errorf("aggregate request payload (%d bytes after JSON encoding) exceeds maximum %d-byte upstream frame budget", estimatedFrame, maxRequestFrameBudgetBytes)
	}
	return nil
}

func jsonEncodedLen(s string) int {
	if s == "" {
		return 0
	}
	raw, err := json.Marshal(s)
	if err != nil {
		return len(s) * 6
	}
	return len(raw)
}

// ConvertToolCalls maps Cursor MCP tool call requests to OpenAI ToolCall items.
func ConvertToolCalls(calls []cursor.ToolCallRequest, includeIndex bool) []ToolCall {
	if len(calls) == 0 {
		return nil
	}
	out := make([]ToolCall, 0, len(calls))
	for i, c := range calls {
		tc := ToolCall{
			ID:   c.ToolCallID,
			Type: "function",
			Function: ToolCallFunction{
				Name:      c.ToolName,
				Arguments: c.ArgumentsJSON,
			},
		}
		if includeIndex {
			idx := i
			tc.Index = &idx
		}
		out = append(out, tc)
	}
	return out
}

// SplitDeltaForCheckpoint inspects an OpenAI message history to see if it ends with
// one or more new user messages following a completed assistant message.
// If so, it returns the canonical hash of the non-system prefix up through that assistant
// message plus the delta user text/images to send when resuming a cached Cursor checkpoint.
func SplitDeltaForCheckpoint(messages []ChatMessage) (prefixHash string, deltaText string, deltaImages []cursor.ImageAttachment, ok bool, err error) {
	var conv []ChatMessage
	for _, m := range messages {
		role := strings.ToLower(strings.TrimSpace(m.Role))
		if role == "system" || role == "developer" {
			continue
		}
		conv = append(conv, m)
	}
	if len(conv) < 2 {
		return "", "", nil, false, nil
	}

	// Trailing messages must all be user messages (not tool results).
	tailStart := len(conv)
	for tailStart > 0 && strings.EqualFold(strings.TrimSpace(conv[tailStart-1].Role), "user") {
		tailStart--
	}
	if tailStart == len(conv) || tailStart == 0 {
		return "", "", nil, false, nil
	}
	// The message immediately preceding the new user turn must be a completed assistant text turn.
	prev := conv[tailStart-1]
	if !strings.EqualFold(strings.TrimSpace(prev.Role), "assistant") || len(prev.ToolCalls) > 0 {
		return "", "", nil, false, nil
	}

	var b strings.Builder
	for i := tailStart; i < len(conv); i++ {
		txt, imgs, parseErr := ExtractMessageContent(conv[i].Content)
		if parseErr != nil {
			return "", "", nil, false, parseErr
		}
		if len(deltaImages)+len(imgs) > maxImagesPerRequest {
			return "", "", nil, false, fmt.Errorf("too many images in request (max %d)", maxImagesPerRequest)
		}
		if b.Len() > 0 && txt != "" {
			b.WriteString("\n\n")
		}
		b.WriteString(txt)
		deltaImages = append(deltaImages, imgs...)
	}
	if strings.TrimSpace(b.String()) == "" && len(deltaImages) == 0 {
		return "", "", nil, false, nil
	}
	if len(deltaImages) > 0 {
		deltaBudget := min(maxAggregateImageBase64Bytes, max(0, maxRequestFrameBudgetBytes-jsonEncodedLen(b.String())))
		deltaImages, _ = compressImagesForBudget(deltaImages, deltaBudget)
	}
	return HashConversationHistory(conv[:tailStart], ""), b.String(), deltaImages, true, nil
}

// extractMessageForHash parses text and raw image_url strings without base64-decoding
// or image-decoding historical screenshots, keeping checkpoint hashing O(bytes) and
// invariant across image compression passes.
func extractMessageForHash(raw json.RawMessage) (string, []string) {
	trimmed := strings.TrimSpace(string(raw))
	if trimmed == "" || trimmed == "null" {
		return "", nil
	}
	var s string
	if json.Unmarshal(raw, &s) == nil {
		return s, nil
	}
	var parts []contentPart
	if json.Unmarshal(raw, &parts) == nil {
		var b strings.Builder
		var imgHashes []string
		for _, p := range parts {
			switch p.Type {
			case "text", "input_text", "output_text":
				if p.Text != "" {
					if b.Len() > 0 {
						b.WriteString("\n")
					}
					b.WriteString(p.Text)
				}
			case "image_url", "input_image":
				urlStr, err := extractImageURLString(p.ImageURL)
				if err != nil {
					urlStr = strings.TrimSpace(string(p.ImageURL))
				}
				sum := sha256.Sum256([]byte(urlStr))
				imgHashes = append(imgHashes, hex.EncodeToString(sum[:]))
			}
		}
		return b.String(), imgHashes
	}
	return trimmed, nil
}

// HashConversationHistory returns a deterministic SHA-256 digest of the non-system
// conversation messages plus an optional newly completed assistant text reply.
func HashConversationHistory(messages []ChatMessage, appendedAssistantText string) string {
	h := sha256.New()
	writeMsg := func(role, text, toolCallID string, toolCalls []ToolCall, imgHashes []string) {
		h.Write([]byte(role))
		h.Write([]byte{0})
		h.Write([]byte(toolCallID))
		h.Write([]byte{0})
		h.Write([]byte(text))
		h.Write([]byte{0})
		for _, tc := range toolCalls {
			h.Write([]byte(tc.ID))
			h.Write([]byte{1})
			h.Write([]byte(tc.Function.Name))
			h.Write([]byte{1})
			h.Write([]byte(tc.Function.Arguments))
			h.Write([]byte{0})
		}
		for _, ih := range imgHashes {
			h.Write([]byte("img:"))
			h.Write([]byte(ih))
			h.Write([]byte{0})
		}
		h.Write([]byte{2})
	}

	for _, m := range messages {
		role := strings.ToLower(strings.TrimSpace(m.Role))
		if role == "system" || role == "developer" {
			continue
		}
		txt, imgHashes := extractMessageForHash(m.Content)
		writeMsg(role, txt, m.ToolCallID, m.ToolCalls, imgHashes)
	}
	if appendedAssistantText != "" {
		writeMsg("assistant", appendedAssistantText, "", nil, nil)
	}
	return hex.EncodeToString(h.Sum(nil))
}

func convertUsage(u cursor.Usage) *Usage {
	if u.InputTokens == 0 && u.OutputTokens == 0 {
		return nil
	}
	out := &Usage{
		PromptTokens:     u.InputTokens,
		CompletionTokens: u.OutputTokens,
		TotalTokens:      u.InputTokens + u.OutputTokens,
	}
	if u.CacheReadTokens > 0 {
		out.PromptTokensDetails = &PromptTokensDetails{
			CachedTokens: u.CacheReadTokens,
		}
	}
	return out
}
