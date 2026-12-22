package openai

import (
	"encoding/json"
	"fmt"
	"strings"

	"github.com/Joey-Tools/cursor2api/pkg/cursor"
)

type contentPart struct {
	Type     string `json:"type"`
	Text     string `json:"text,omitempty"`
	ImageURL *struct {
		URL string `json:"url,omitempty"`
	} `json:"image_url,omitempty"`
}

// ExtractMessageText extracts plain text from an OpenAI message content field
// (which may be null, a JSON string, or an array of content parts).
func ExtractMessageText(raw json.RawMessage) string {
	trimmed := strings.TrimSpace(string(raw))
	if trimmed == "" || trimmed == "null" {
		return ""
	}
	var s string
	if json.Unmarshal(raw, &s) == nil {
		return s
	}
	var parts []contentPart
	if json.Unmarshal(raw, &parts) == nil {
		var b strings.Builder
		for _, p := range parts {
			switch p.Type {
			case "text", "input_text", "output_text":
				if p.Text != "" {
					if b.Len() > 0 {
						b.WriteString("\n")
					}
					b.WriteString(p.Text)
				}
			case "image_url":
				if b.Len() > 0 {
					b.WriteString("\n")
				}
				b.WriteString("[image attachment omitted]")
			}
		}
		return b.String()
	}
	return trimmed
}

// ExtractTrailingToolResults checks whether messages end with one or more role="tool"
// results responding to a preceding assistant tool_calls turn.
func ExtractTrailingToolResults(messages []ChatMessage) []cursor.ToolResult {
	if len(messages) == 0 {
		return nil
	}
	idx := len(messages) - 1
	for idx >= 0 && strings.EqualFold(messages[idx].Role, "tool") {
		idx--
	}
	if idx == len(messages)-1 {
		return nil
	}
	var out []cursor.ToolResult
	for i := idx + 1; i < len(messages); i++ {
		m := messages[i]
		if m.ToolCallID == "" {
			continue
		}
		out = append(out, cursor.ToolResult{
			ToolCallID: m.ToolCallID,
			Content:    ExtractMessageText(m.Content),
		})
	}
	return out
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

// BuildPrompts separates OpenAI system/developer messages (plus tool execution rule)
// from the user/conversation prompt text. SessionManager decides per account whether
// to pass systemPrompt natively via AgentRunRequest.customSystemPrompt or fall back
// to embedding it in UserMessage.text.
func BuildPrompts(messages []ChatMessage, cursorTools []cursor.McpToolDefinition, extraToolInstruction ...string) (systemPrompt string, userPrompt string) {
	var sysParts []string
	var convParts []ChatMessage

	for _, m := range messages {
		role := strings.ToLower(strings.TrimSpace(m.Role))
		if role == "system" || role == "developer" {
			if txt := strings.TrimSpace(ExtractMessageText(m.Content)); txt != "" {
				sysParts = append(sysParts, txt)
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

	systemPrompt = strings.Join(sysParts, "\n\n")

	// Single plain user turn: pass cleanly without synthetic transcript tags.
	if len(convParts) == 1 && strings.EqualFold(convParts[0].Role, "user") {
		return systemPrompt, ExtractMessageText(convParts[0].Content)
	}

	var b strings.Builder
	for i, m := range convParts {
		if i > 0 {
			b.WriteString("\n\n")
		}
		role := strings.ToLower(strings.TrimSpace(m.Role))
		text := ExtractMessageText(m.Content)
		switch role {
		case "user":
			b.WriteString("<user>\n")
			b.WriteString(text)
			b.WriteString("\n</user>")
		case "assistant":
			b.WriteString("<assistant>\n")
			if text != "" {
				b.WriteString(text)
			}
			for _, tc := range m.ToolCalls {
				if text != "" {
					b.WriteString("\n")
				}
				b.WriteString(fmt.Sprintf("[tool_call id=%s name=%s arguments=%s]", tc.ID, tc.Function.Name, tc.Function.Arguments))
			}
			b.WriteString("\n</assistant>")
		case "tool":
			b.WriteString(fmt.Sprintf("<tool_result tool_call_id=%q>\n", m.ToolCallID))
			b.WriteString(text)
			b.WriteString("\n</tool_result>")
		default:
			b.WriteString(fmt.Sprintf("<%s>\n%s\n</%s>", role, text, role))
		}
	}
	return systemPrompt, b.String()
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

func convertUsage(u cursor.Usage) *Usage {
	if u.InputTokens == 0 && u.OutputTokens == 0 {
		return nil
	}
	return &Usage{
		PromptTokens:     u.InputTokens,
		CompletionTokens: u.OutputTokens,
		TotalTokens:      u.InputTokens + u.OutputTokens,
	}
}
