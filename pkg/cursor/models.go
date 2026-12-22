package cursor

import (
	"context"
	"strings"
	"sync"
	"time"
)

const (
	DefaultModelID  = "gemini-4-neon-high"
	defaultCacheTTL = 5 * time.Minute
)

// ModelCatalog caches Cursor usable models and resolves aliases such as "gemini-4-neon".
type ModelCatalog struct {
	fetcher func(context.Context) ([]UsableModel, error)
	ttl     time.Duration

	mu        sync.RWMutex
	models    []UsableModel
	fetchedAt time.Time
}

// NewModelCatalog builds a caching catalog backed by a GetUsableModels fetcher.
func NewModelCatalog(fetcher func(context.Context) ([]UsableModel, error), ttl time.Duration) *ModelCatalog {
	if ttl <= 0 {
		ttl = defaultCacheTTL
	}
	return &ModelCatalog{
		fetcher: fetcher,
		ttl:     ttl,
	}
}

// List returns cached models or refreshes from upstream when the cache is stale.
func (c *ModelCatalog) List(ctx context.Context) ([]UsableModel, error) {
	c.mu.RLock()
	if len(c.models) > 0 && time.Since(c.fetchedAt) < c.ttl {
		out := make([]UsableModel, len(c.models))
		copy(out, c.models)
		c.mu.RUnlock()
		return out, nil
	}
	c.mu.RUnlock()

	models, err := c.fetcher(ctx)
	if err != nil {
		// Fall back to stale cache if available so transient blips don't break /v1/models.
		c.mu.RLock()
		if len(c.models) > 0 {
			out := make([]UsableModel, len(c.models))
			copy(out, c.models)
			c.mu.RUnlock()
			return out, nil
		}
		c.mu.RUnlock()
		return nil, err
	}

	c.mu.Lock()
	c.models = make([]UsableModel, len(models))
	copy(c.models, models)
	c.fetchedAt = time.Now()
	c.mu.Unlock()

	return models, nil
}

// Resolve maps a requested model name or alias to a canonical UsableModel.
// If the model isn't found in the catalog (or catalog fetch fails), it returns a synthetic ModelDetails
// preserving the requested ID so new Cursor models work without code changes.
func (c *ModelCatalog) Resolve(ctx context.Context, requested, fallback string) UsableModel {
	return c.ResolveWithEffort(ctx, requested, fallback, "")
}

// ResolveWithEffort resolves requested model + optional OpenAI reasoning_effort
// (e.g. "gemini-4-neon" + "xhigh" -> "gemini-4-neon-xhigh") and optional 1M context
// selectors (e.g. "gemini-4-neon-1m", "gemini-4-neon-xhigh-1m", "gemini-4-neon[context=1m,effort=high]").
func (c *ModelCatalog) ResolveWithEffort(ctx context.Context, requested, fallback, reasoningEffort string) UsableModel {
	name := strings.TrimSpace(requested)
	if name == "" {
		name = strings.TrimSpace(fallback)
	}
	if name == "" {
		name = DefaultModelID
	}

	// Normalize common prefixes (e.g. "cursor/gemini-4-neon" or "google/gemini-4-neon").
	if idx := strings.LastIndex(name, "/"); idx >= 0 && idx+1 < len(name) {
		name = name[idx+1:]
	}

	effort := strings.ToLower(strings.TrimSpace(reasoningEffort))
	want1M := false
	var extraParams []ModelParameterValue

	// Parse Cursor-style bracket parameters such as gemini-4-neon[context=1m,effort=high].
	if open := strings.IndexByte(name, '['); open > 0 && strings.HasSuffix(name, "]") {
		paramStr := name[open+1 : len(name)-1]
		name = strings.TrimSpace(name[:open])
		for _, pair := range strings.Split(paramStr, ",") {
			k, v, ok := strings.Cut(strings.TrimSpace(pair), "=")
			if !ok {
				continue
			}
			k = strings.ToLower(strings.TrimSpace(k))
			v = strings.ToLower(strings.TrimSpace(v))
			switch k {
			case "context":
				if v == "1m" {
					want1M = true
				} else if v != "" {
					extraParams = append(extraParams, ModelParameterValue{ID: "context", Value: v})
				}
			case "effort", "reasoning_effort":
				if effort == "" && v != "" {
					effort = v
				}
			default:
				if k != "" && v != "" {
					extraParams = append(extraParams, ModelParameterValue{ID: k, Value: v})
				}
			}
		}
	}

	// Parse "-1m" suffix or "-1m-<effort>" infix (e.g. gemini-4-neon-1m, gemini-4-neon-high-1m, gemini-4-neon-1m-xhigh).
	name, suffix1M, suffixEffort := strip1MModifier(name)
	if suffix1M {
		want1M = true
	}
	if effort == "" && suffixEffort != "" {
		effort = suffixEffort
	}

	var resolved UsableModel
	matched := false
	models, err := c.List(ctx)
	if err == nil {
		if effort != "" {
			if m, ok := findModelByID(models, name+"-"+effort); ok {
				resolved = m
				matched = true
			}
		}
		if !matched {
			if m, ok := findModelByID(models, name); ok {
				// If caller passed a base alias (like "gemini-4-neon" which aliases "gemini-4-neon-high")
				// alongside a different effort, try swapping the effort suffix.
				if effort != "" {
					if base, hadSuffix := stripEffortSuffix(m.ModelID); hadSuffix {
						if variant, ok := findModelByID(models, base+"-"+effort); ok {
							m = variant
						}
					}
				}
				resolved = m
				matched = true
			}
		}
	}

	if !matched {
		// Built-in convenience alias when catalog hasn't been fetched yet.
		if strings.EqualFold(name, "gemini-4-neon") {
			switch effort {
			case "low", "medium", "high", "xhigh":
				name = "gemini-4-neon-" + effort
			default:
				name = DefaultModelID
			}
		}
		resolved = UsableModel{
			ModelID:          name,
			DisplayModelID:   name,
			DisplayName:      name,
			DisplayNameShort: name,
		}
	}

	if want1M {
		resolved.MaxMode = true
		extraParams = append([]ModelParameterValue{{ID: "context", Value: "1m"}}, extraParams...)
	}
	if len(extraParams) > 0 {
		resolved.Parameters = extraParams
	}
	return resolved
}

func strip1MModifier(name string) (base string, is1M bool, effort string) {
	lower := strings.ToLower(name)
	if strings.HasSuffix(lower, "-1m") && len(name) > 3 {
		return name[:len(name)-3], true, ""
	}
	for _, eff := range []string{"none", "low", "medium", "high", "xhigh", "max"} {
		marker := "-1m-" + eff
		if strings.HasSuffix(lower, marker) && len(name) > len(marker) {
			return name[:len(name)-len(marker)], true, eff
		}
	}
	return name, false, ""
}

func findModelByID(models []UsableModel, target string) (UsableModel, bool) {
	lower := strings.ToLower(target)
	for _, m := range models {
		if strings.EqualFold(m.ModelID, target) || strings.EqualFold(m.DisplayModelID, target) {
			return m, true
		}
	}
	for _, m := range models {
		for _, alias := range m.Aliases {
			if strings.ToLower(alias) == lower {
				return m, true
			}
		}
	}
	return UsableModel{}, false
}

func stripEffortSuffix(modelID string) (string, bool) {
	for _, suffix := range []string{"-none", "-low", "-medium", "-high", "-xhigh", "-max"} {
		if strings.HasSuffix(strings.ToLower(modelID), suffix) {
			return modelID[:len(modelID)-len(suffix)], true
		}
	}
	return modelID, false
}
