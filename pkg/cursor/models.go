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
// (e.g. "gemini-4-neon" + "xhigh" -> "gemini-4-neon-xhigh") when a matching variant exists.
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

	models, err := c.List(ctx)
	if err == nil {
		if effort != "" {
			if m, ok := findModelByID(models, name+"-"+effort); ok {
				return m
			}
		}
		if m, ok := findModelByID(models, name); ok {
			// If caller passed a base alias (like "gemini-4-neon" which aliases "gemini-4-neon-high")
			// alongside a different effort, try swapping the effort suffix.
			if effort != "" {
				if base, hadSuffix := stripEffortSuffix(m.ModelID); hadSuffix {
					if variant, ok := findModelByID(models, base+"-"+effort); ok {
						return variant
					}
				}
			}
			return m
		}
	}

	// Built-in convenience alias when catalog hasn't been fetched yet.
	if strings.EqualFold(name, "gemini-4-neon") {
		switch effort {
		case "low", "medium", "high", "xhigh":
			name = "gemini-4-neon-" + effort
		default:
			name = DefaultModelID
		}
	}
	return UsableModel{
		ModelID:          name,
		DisplayModelID:   name,
		DisplayName:      name,
		DisplayNameShort: name,
	}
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
