package cursor

import (
	"encoding/json"
	"fmt"
	"strconv"
	"strings"
)

// FlexInt64 unmarshals either a JSON number or a Protobuf-JSON int64 string.
type FlexInt64 int64

func (f *FlexInt64) UnmarshalJSON(data []byte) error {
	s := strings.TrimSpace(string(data))
	if s == "" || s == "null" {
		*f = 0
		return nil
	}
	if len(s) >= 2 && s[0] == '"' && s[len(s)-1] == '"' {
		unquoted, err := strconv.Unquote(s)
		if err != nil {
			return err
		}
		if unquoted == "" {
			*f = 0
			return nil
		}
		v, err := strconv.ParseInt(unquoted, 10, 64)
		if err != nil {
			return err
		}
		*f = FlexInt64(v)
		return nil
	}
	v, err := strconv.ParseInt(s, 10, 64)
	if err != nil {
		return err
	}
	*f = FlexInt64(v)
	return nil
}

// GetUsableModelsRequest is the request payload for agent.v1.AgentService/GetUsableModels.
type GetUsableModelsRequest struct {
	CustomModelIDs []string `json:"customModelIds,omitempty"`
}

// GetUsableModelsResponse is the response payload for agent.v1.AgentService/GetUsableModels.
type GetUsableModelsResponse struct {
	Models []UsableModel `json:"models"`
}

// UsableModel describes a model returned by Cursor AgentService/GetUsableModels.
type UsableModel struct {
	ModelID          string                `json:"modelId"`
	DisplayModelID   string                `json:"displayModelId,omitempty"`
	DisplayName      string                `json:"displayName,omitempty"`
	DisplayNameShort string                `json:"displayNameShort,omitempty"`
	Aliases          []string              `json:"aliases,omitempty"`
	MaxMode          bool                  `json:"maxMode,omitempty"`
	Parameters       []ModelParameterValue `json:"-"`
}

// ModelParameterValue sets a Cursor model parameter (e.g. id="context", value="1m").
type ModelParameterValue struct {
	ID    string `json:"id"`
	Value string `json:"value"`
}

// Cursor AgentMode enum values (agent.v1.AgentMode).
const (
	AgentModeUnspecified = 0
	AgentModeAgent       = 1
	AgentModeAsk         = 2
	AgentModePlan        = 3
)

// AgentClientMessage is a client-to-server frame on agent.v1.AgentService/Run.
type AgentClientMessage struct {
	RunRequest               *AgentRunRequest          `json:"runRequest,omitempty"`
	ExecClientMessage        *ExecClientMessage        `json:"execClientMessage,omitempty"`
	ExecClientControlMessage *ExecClientControlMessage `json:"execClientControlMessage,omitempty"`
	KvClientMessage          *KvClientMessage          `json:"kvClientMessage,omitempty"`
	ConversationAction       *ConversationAction       `json:"conversationAction,omitempty"`
	InteractionResponse      *InteractionResponse      `json:"interactionResponse,omitempty"`
	ClientHeartbeat          *struct{}                 `json:"clientHeartbeat,omitempty"`
}

// ExecClientControlMessage carries control frames (such as streamClose for shellStreamArgs
// or throw for unsupported/failed exec requests) on agent.v1.AgentService/Run.
type ExecClientControlMessage struct {
	StreamClose *ExecClientStreamClose `json:"streamClose,omitempty"`
	Throw       *ExecClientThrow       `json:"throw,omitempty"`
	Heartbeat   *ExecClientHeartbeat   `json:"heartbeat,omitempty"`
}

type ExecClientStreamClose struct {
	ID uint32 `json:"id"`
}

type ExecClientThrow struct {
	ID    uint32 `json:"id"`
	Error string `json:"error"`
}

type ExecClientHeartbeat struct {
	ID uint32 `json:"id"`
}

// AgentRunRequest initializes a Cursor agent run turn.
type AgentRunRequest struct {
	ConversationState          json.RawMessage     `json:"conversationState"`
	Action                     *ConversationAction `json:"action,omitempty"`
	ModelDetails               *ModelDetails       `json:"modelDetails,omitempty"`
	RequestedModel             *RequestedModel     `json:"requestedModel,omitempty"`
	McpTools                   *McpTools           `json:"mcpTools,omitempty"`
	ConversationID             string              `json:"conversationId,omitempty"`
	CustomSystemPrompt         string              `json:"customSystemPrompt,omitempty"`
	ClientSupportsInlineImages bool                `json:"clientSupportsInlineImages,omitempty"`
	EmitModelCallUsage         bool                `json:"emitModelCallUsage,omitempty"`
}

// ModelDetails carries legacy model selection metadata alongside RequestedModel.
type ModelDetails struct {
	ModelID          string `json:"modelId,omitempty"`
	DisplayModelID   string `json:"displayModelId,omitempty"`
	DisplayName      string `json:"displayName,omitempty"`
	DisplayNameShort string `json:"displayNameShort,omitempty"`
	MaxMode          bool   `json:"maxMode,omitempty"`
}

// RequestedModel identifies the requested Cursor model.
type RequestedModel struct {
	ModelID    string                `json:"modelId"`
	MaxMode    bool                  `json:"maxMode,omitempty"`
	Parameters []ModelParameterValue `json:"parameters,omitempty"`
}

// ConversationAction carries a user message or control action.
type ConversationAction struct {
	UserMessageAction *UserMessageAction `json:"userMessageAction,omitempty"`
	CancelAction      *struct{}          `json:"cancelAction,omitempty"`
}

// UserMessageAction carries the user message and initial RequestContext.
type UserMessageAction struct {
	UserMessage    *UserMessage    `json:"userMessage,omitempty"`
	RequestContext *RequestContext `json:"requestContext,omitempty"`
}

// UserMessage carries a prompt turn. Mode 1 = Agent, Mode 2 = Ask.
type UserMessage struct {
	Text            string           `json:"text"`
	MessageID       string           `json:"messageId"`
	SelectedContext *SelectedContext `json:"selectedContext,omitempty"`
	Mode            int              `json:"mode"`
}

// SelectedContext carries inline attachments (such as user-provided images) for a turn.
type SelectedContext struct {
	SelectedImages []SelectedImage `json:"selectedImages,omitempty"`
}

// SelectedImage carries one inline base64-encoded image attachment in a UserMessage.
type SelectedImage struct {
	Data      string          `json:"data"`
	UUID      string          `json:"uuid"`
	Path      string          `json:"path,omitempty"`
	Dimension *ImageDimension `json:"dimension,omitempty"`
	MimeType  string          `json:"mimeType,omitempty"`
}

// ImageDimension describes pixel dimensions of an attached image.
type ImageDimension struct {
	Width  int `json:"width"`
	Height int `json:"height"`
}

// RequestContext describes the client environment and declared MCP tools.
type RequestContext struct {
	Env                        *RequestContextEnv  `json:"env,omitempty"`
	Tools                      []McpToolDefinition `json:"tools,omitempty"`
	WebSearchEnabled           *bool               `json:"webSearchEnabled,omitempty"`
	WebFetchEnabled            *bool               `json:"webFetchEnabled,omitempty"`
	ReadLintsEnabled           *bool               `json:"readLintsEnabled,omitempty"`
	SearchConversationsEnabled *bool               `json:"searchConversationsEnabled,omitempty"`
}

// RequestContextEnv describes the host environment metadata required by Cursor.
type RequestContextEnv struct {
	OSVersion      string   `json:"osVersion,omitempty"`
	WorkspacePaths []string `json:"workspacePaths,omitempty"`
	Shell          string   `json:"shell,omitempty"`
	TimeZone       string   `json:"timeZone,omitempty"`
}

// McpTools wraps registered MCP tool definitions.
type McpTools struct {
	McpTools []McpToolDefinition `json:"mcpTools,omitempty"`
}

// McpToolDefinition declares a client-handled tool to Cursor AgentService.
type McpToolDefinition struct {
	Name               string `json:"name"`
	ProviderIdentifier string `json:"providerIdentifier"`
	ToolName           string `json:"toolName"`
	Description        string `json:"description,omitempty"`
	InputSchemaJSON    string `json:"inputSchemaJson,omitempty"`
}

// AgentServerMessage is a server-to-client frame from agent.v1.AgentService/Run.
type AgentServerMessage struct {
	InteractionUpdate            *InteractionUpdate `json:"interactionUpdate,omitempty"`
	ExecServerMessage            *ExecServerMessage `json:"execServerMessage,omitempty"`
	ExecServerControlMessage     json.RawMessage    `json:"execServerControlMessage,omitempty"`
	KvServerMessage              *KvServerMessage   `json:"kvServerMessage,omitempty"`
	ConversationCheckpointUpdate json.RawMessage    `json:"conversationCheckpointUpdate,omitempty"`
	InteractionQuery             *InteractionQuery  `json:"interactionQuery,omitempty"`
}

// InteractionQuery asks the client for an interactive approval/decision during a run.
type InteractionQuery struct {
	ID                          uint32          `json:"id"`
	WebSearchRequestQuery       json.RawMessage `json:"webSearchRequestQuery,omitempty"`
	AskQuestionInteractionQuery json.RawMessage `json:"askQuestionInteractionQuery,omitempty"`
	SwitchModeRequestQuery      json.RawMessage `json:"switchModeRequestQuery,omitempty"`
	CreatePlanRequestQuery      json.RawMessage `json:"createPlanRequestQuery,omitempty"`
	SetupVmEnvironmentArgs      json.RawMessage `json:"setupVmEnvironmentArgs,omitempty"`
	WebFetchRequestQuery        json.RawMessage `json:"webFetchRequestQuery,omitempty"`
	PrManagementRequestQuery    json.RawMessage `json:"prManagementRequestQuery,omitempty"`
	McpAuthRequestQuery         json.RawMessage `json:"mcpAuthRequestQuery,omitempty"`
	GenerateImageRequestQuery   json.RawMessage `json:"generateImageRequestQuery,omitempty"`
	ReplaceEnvArgs              json.RawMessage `json:"replaceEnvArgs,omitempty"`
	ConnectScmRequestQuery      json.RawMessage `json:"connectScmRequestQuery,omitempty"`
}

// InteractionResponse replies to an InteractionQuery so the server never stalls waiting for UI input.
type InteractionResponse struct {
	ID                             uint32                    `json:"id"`
	WebSearchRequestResponse       *RejectedOnlyResponse     `json:"webSearchRequestResponse,omitempty"`
	AskQuestionInteractionResponse *AskQuestionResponse      `json:"askQuestionInteractionResponse,omitempty"`
	SwitchModeRequestResponse      *ApprovedOrRejected       `json:"switchModeRequestResponse,omitempty"`
	CreatePlanRequestResponse      *CreatePlanResponse       `json:"createPlanRequestResponse,omitempty"`
	SetupVmEnvironmentResult       *SetupVmEnvironmentResult `json:"setupVmEnvironmentResult,omitempty"`
	WebFetchRequestResponse        *RejectedOnlyResponse     `json:"webFetchRequestResponse,omitempty"`
	PrManagementResult             *GenericErrorResult       `json:"prManagementResult,omitempty"`
	McpAuthRequestResponse         *RejectedOnlyResponse     `json:"mcpAuthRequestResponse,omitempty"`
	GenerateImageRequestResponse   *RejectedOnlyResponse     `json:"generateImageRequestResponse,omitempty"`
	ReplaceEnvResult               *ReplaceEnvResult         `json:"replaceEnvResult,omitempty"`
	ConnectScmRequestResponse      *RejectedOnlyResponse     `json:"connectScmRequestResponse,omitempty"`
}

type ApprovedOrRejected struct {
	Approved *struct{}   `json:"approved,omitempty"`
	Rejected *ReasonOnly `json:"rejected,omitempty"`
}

type RejectedOnlyResponse struct {
	Rejected *ReasonOnly `json:"rejected,omitempty"`
}

type AskQuestionResponse struct {
	Result *GenericRejected `json:"result,omitempty"`
}

type CreatePlanResponse struct {
	Result *GenericErrorResult `json:"result,omitempty"`
}

type SetupVmEnvironmentResult struct {
	Success *struct{} `json:"success,omitempty"`
}

type ReplaceEnvResult struct {
	Failure *ErrorOnly `json:"failure,omitempty"`
}

// InteractionUpdate carries streaming text, thinking, tool lifecycle, and usage updates.
type InteractionUpdate struct {
	TextDelta          *TextDeltaUpdate          `json:"textDelta,omitempty"`
	ThinkingDelta      *ThinkingDeltaUpdate      `json:"thinkingDelta,omitempty"`
	ThinkingCompleted  *ThinkingCompletedUpdate  `json:"thinkingCompleted,omitempty"`
	ToolCallStarted    json.RawMessage           `json:"toolCallStarted,omitempty"`
	ToolCallCompleted  json.RawMessage           `json:"toolCallCompleted,omitempty"`
	PartialToolCall    json.RawMessage           `json:"partialToolCall,omitempty"`
	ToolRequestsListed *ToolRequestsListedUpdate `json:"toolRequestsListed,omitempty"`
	ModelCallCompleted *ModelCallCompletedUpdate `json:"modelCallCompleted,omitempty"`
	TurnEnded          *TurnEndedUpdate          `json:"turnEnded,omitempty"`
	Heartbeat          *struct{}                 `json:"heartbeat,omitempty"`
	TokenDelta         *TokenDeltaUpdate         `json:"tokenDelta,omitempty"`
	StepCompleted      json.RawMessage           `json:"stepCompleted,omitempty"`
}

// ModelCallCompletedUpdate reports exact per-LLM-call token usage when
// AgentRunRequest.EmitModelCallUsage is enabled (unlike TurnEndedUpdate, which
// reports the cumulative sum across all sub-turns in the AgentService/Run stream).
type ModelCallCompletedUpdate struct {
	ModelCallID      string    `json:"modelCallId,omitempty"`
	InputTokens      FlexInt64 `json:"inputTokens,omitempty"`
	OutputTokens     FlexInt64 `json:"outputTokens,omitempty"`
	CacheReadTokens  FlexInt64 `json:"cacheReadTokens,omitempty"`
	CacheWriteTokens FlexInt64 `json:"cacheWriteTokens,omitempty"`
	ReasoningTokens  FlexInt64 `json:"reasoningTokens,omitempty"`
}

type TokenDeltaUpdate struct {
	Tokens FlexInt64 `json:"tokens,omitempty"`
}

type TextDeltaUpdate struct {
	Text           string `json:"text"`
	IsServerNotice bool   `json:"isServerNotice,omitempty"`
}

type ThinkingDeltaUpdate struct {
	Text          string `json:"text"`
	ThinkingStyle string `json:"thinkingStyle,omitempty"`
}

type ThinkingCompletedUpdate struct {
	ThinkingDurationMs FlexInt64 `json:"thinkingDurationMs,omitempty"`
}

type ToolRequestsListedUpdate struct {
	CallCount int `json:"callCount"`
}

type TurnEndedUpdate struct {
	InputTokens      FlexInt64 `json:"inputTokens,omitempty"`
	OutputTokens     FlexInt64 `json:"outputTokens,omitempty"`
	CacheReadTokens  FlexInt64 `json:"cacheReadTokens,omitempty"`
	CacheWriteTokens FlexInt64 `json:"cacheWriteTokens,omitempty"`
	ReasoningTokens  FlexInt64 `json:"reasoningTokens,omitempty"`
	EndedAtMs        FlexInt64 `json:"endedAtMs,omitempty"`
}

// ExecServerMessage is a server request asking the client to execute a tool or supply context.
type ExecServerMessage struct {
	ID                            uint32          `json:"id"`
	ExecID                        string          `json:"execId,omitempty"`
	RequestContextArgs            json.RawMessage `json:"requestContextArgs,omitempty"`
	McpStateExecArgs              json.RawMessage `json:"mcpStateExecArgs,omitempty"`
	McpArgs                       *McpArgs        `json:"mcpArgs,omitempty"`
	McpAllowlistPrecheckArgs      json.RawMessage `json:"mcpAllowlistPrecheckArgs,omitempty"`
	ShellAllowlistPrecheckArgs    json.RawMessage `json:"shellAllowlistPrecheckArgs,omitempty"`
	WebFetchAllowlistPrecheckArgs json.RawMessage `json:"webFetchAllowlistPrecheckArgs,omitempty"`
	ShellArgs                     json.RawMessage `json:"shellArgs,omitempty"`
	ShellStreamArgs               json.RawMessage `json:"shellStreamArgs,omitempty"`
	MiniSweAgentBashArgs          json.RawMessage `json:"miniSweAgentBashArgs,omitempty"`
	ReadArgs                      json.RawMessage `json:"readArgs,omitempty"`
	RedactedReadArgs              json.RawMessage `json:"redactedReadArgs,omitempty"`
	WriteArgs                     json.RawMessage `json:"writeArgs,omitempty"`
	DeleteArgs                    json.RawMessage `json:"deleteArgs,omitempty"`
	GrepArgs                      json.RawMessage `json:"grepArgs,omitempty"`
	LsArgs                        json.RawMessage `json:"lsArgs,omitempty"`
	FetchArgs                     json.RawMessage `json:"fetchArgs,omitempty"`
	DiagnosticsArgs               json.RawMessage `json:"diagnosticsArgs,omitempty"`
	BackgroundShellSpawnArgs      json.RawMessage `json:"backgroundShellSpawnArgs,omitempty"`
	ListMcpResourcesExecArgs      json.RawMessage `json:"listMcpResourcesExecArgs,omitempty"`
	ReadMcpResourceExecArgs       json.RawMessage `json:"readMcpResourceExecArgs,omitempty"`
	SubagentArgs                  json.RawMessage `json:"subagentArgs,omitempty"`
	SubagentAwaitArgs             json.RawMessage `json:"subagentAwaitArgs,omitempty"`
	ForceBackgroundShellArgs      json.RawMessage `json:"forceBackgroundShellArgs,omitempty"`
	ForceBackgroundSubagentArgs   json.RawMessage `json:"forceBackgroundSubagentArgs,omitempty"`
	WriteShellStdinArgs           json.RawMessage `json:"writeShellStdinArgs,omitempty"`
	ExecuteHookArgs               json.RawMessage `json:"executeHookArgs,omitempty"`
	RecordScreenArgs              json.RawMessage `json:"recordScreenArgs,omitempty"`
	ComputerUseArgs               json.RawMessage `json:"computerUseArgs,omitempty"`
	ComputerUseEndTurnArgs        json.RawMessage `json:"computerUseEndTurnArgs,omitempty"`
	CanvasDiagnosticsArgs         json.RawMessage `json:"canvasDiagnosticsArgs,omitempty"`
	ConversationSearchArgs        json.RawMessage `json:"conversationSearchArgs,omitempty"`
	AgentStoreConflictArgs        json.RawMessage `json:"agentStoreConflictArgs,omitempty"`
	GitDiffRequest                json.RawMessage `json:"gitDiffRequest,omitempty"`
	SmartModeClassifierArgs       json.RawMessage `json:"smartModeClassifierArgs,omitempty"`
}

// ShellExecArgs parses the relevant fields of Cursor's shellArgs / shellStreamArgs payload.
type ShellExecArgs struct {
	Command          string `json:"command"`
	WorkingDirectory string `json:"workingDirectory,omitempty"`
	ToolCallID       string `json:"toolCallId,omitempty"`
	Description      string `json:"description,omitempty"`
}

// ReadExecArgs parses the relevant fields of Cursor's readArgs / redactedReadArgs payload.
type ReadExecArgs struct {
	Path       string `json:"path"`
	ToolCallID string `json:"toolCallId,omitempty"`
	Offset     int    `json:"offset,omitempty"`
	Limit      int    `json:"limit,omitempty"`
}

// McpArgs holds the structured invocation of a registered MCP tool.
type McpArgs struct {
	Name               string          `json:"name"`
	Args               json.RawMessage `json:"args,omitempty"`
	ToolCallID         string          `json:"toolCallId"`
	ProviderIdentifier string          `json:"providerIdentifier,omitempty"`
	ToolName           string          `json:"toolName"`
	ServerIdentifier   string          `json:"serverIdentifier,omitempty"`
}

// ExecClientMessage replies to an ExecServerMessage.
type ExecClientMessage struct {
	ID                              uint32                   `json:"id"`
	ExecID                          string                   `json:"execId,omitempty"`
	RequestContextResult            *RequestContextResult    `json:"requestContextResult,omitempty"`
	McpStateExecResult              *McpStateExecResult      `json:"mcpStateExecResult,omitempty"`
	McpResult                       *McpResult               `json:"mcpResult,omitempty"`
	McpAllowlistPrecheckResult      *AllowlistPrecheckResult `json:"mcpAllowlistPrecheckResult,omitempty"`
	ShellAllowlistPrecheckResult    *AllowlistPrecheckResult `json:"shellAllowlistPrecheckResult,omitempty"`
	WebFetchAllowlistPrecheckResult *AllowlistPrecheckResult `json:"webFetchAllowlistPrecheckResult,omitempty"`
	ShellResult                     *ShellResult             `json:"shellResult,omitempty"`
	ShellStream                     *ShellStream             `json:"shellStream,omitempty"`
	MiniSweAgentBashResult          *ShellResult             `json:"miniSweAgentBashResult,omitempty"`
	ReadResult                      *ReadResult              `json:"readResult,omitempty"`
	RedactedReadResult              *ReadResult              `json:"redactedReadResult,omitempty"`
	WriteResult                     *WriteResult             `json:"writeResult,omitempty"`
	DeleteResult                    *GenericRejected         `json:"deleteResult,omitempty"`
	GrepResult                      *GenericErrorResult      `json:"grepResult,omitempty"`
	LsResult                        *GenericErrorResult      `json:"lsResult,omitempty"`
	FetchResult                     *GenericErrorResult      `json:"fetchResult,omitempty"`
	DiagnosticsResult               *GenericRejected         `json:"diagnosticsResult,omitempty"`
	BackgroundShellSpawnResult      *GenericRejected         `json:"backgroundShellSpawnResult,omitempty"`
	ListMcpResourcesExecResult      *GenericRejected         `json:"listMcpResourcesExecResult,omitempty"`
	ReadMcpResourceExecResult       *GenericRejected         `json:"readMcpResourceExecResult,omitempty"`
	SubagentResult                  *GenericErrorResult      `json:"subagentResult,omitempty"`
	SubagentAwaitResult             *GenericErrorResult      `json:"subagentAwaitResult,omitempty"`
	ForceBackgroundShellResult      *ForceBackgroundResult   `json:"forceBackgroundShellResult,omitempty"`
	ForceBackgroundSubagentResult   *ForceBackgroundResult   `json:"forceBackgroundSubagentResult,omitempty"`
	WriteShellStdinResult           *GenericErrorResult      `json:"writeShellStdinResult,omitempty"`
	ExecuteHookResult               *ExecuteHookResult       `json:"executeHookResult,omitempty"`
	RecordScreenResult              *RecordScreenResult      `json:"recordScreenResult,omitempty"`
	ComputerUseResult               *GenericErrorResult      `json:"computerUseResult,omitempty"`
	ComputerUseEndTurnResult        *struct{}                `json:"computerUseEndTurnResult,omitempty"`
	CanvasDiagnosticsResult         *GenericErrorResult      `json:"canvasDiagnosticsResult,omitempty"`
	ConversationSearchResult        *GenericErrorResult      `json:"conversationSearchResult,omitempty"`
	AgentStoreConflictResult        *GenericErrorResult      `json:"agentStoreConflictResult,omitempty"`
	SmartModeClassifierResult       *GenericErrorResult      `json:"smartModeClassifierResult,omitempty"`
}

type ForceBackgroundResult struct {
	Status int `json:"status"`
}

type ExecuteHookResult struct {
	Response *struct{} `json:"response,omitempty"`
}

type RecordScreenResult struct {
	Failure *ErrorOnly `json:"failure,omitempty"`
}

type AllowlistPrecheckResult struct {
	Allowlisted bool `json:"allowlisted"`
}

type RequestContextResult struct {
	Success *RequestContextSuccess `json:"success,omitempty"`
}

type RequestContextSuccess struct {
	RequestContext *RequestContext `json:"requestContext,omitempty"`
}

type McpStateExecResult struct {
	Success *McpStateSuccess `json:"success,omitempty"`
}

type McpStateSuccess struct {
	Servers []McpStateServer `json:"servers,omitempty"`
}

type McpStateServer struct {
	ServerName       string              `json:"serverName"`
	ServerIdentifier string              `json:"serverIdentifier"`
	Status           string              `json:"status"`
	Tools            []McpToolDefinition `json:"tools,omitempty"`
}

type McpResult struct {
	Success *McpSuccess `json:"success,omitempty"`
	Error   *McpError   `json:"error,omitempty"`
}

type McpSuccess struct {
	Content []McpToolResultContentItem `json:"content,omitempty"`
	IsError bool                       `json:"isError,omitempty"`
}

type McpToolResultContentItem struct {
	Text  *McpTextContent  `json:"text,omitempty"`
	Image *McpImageContent `json:"image,omitempty"`
}

type McpTextContent struct {
	Text string `json:"text"`
}

type McpImageContent struct {
	Data     string `json:"data"`
	MimeType string `json:"mimeType"`
}

type McpError struct {
	Error string `json:"error"`
}

type ShellResult struct {
	Success  *ShellSuccess  `json:"success,omitempty"`
	Failure  *ShellFailure  `json:"failure,omitempty"`
	Rejected *ShellRejected `json:"rejected,omitempty"`
}

type ShellSuccess struct {
	Command          string `json:"command"`
	WorkingDirectory string `json:"workingDirectory"`
	ExitCode         int    `json:"exitCode"`
	Stdout           string `json:"stdout,omitempty"`
	Stderr           string `json:"stderr,omitempty"`
}

type ShellFailure struct {
	Command          string `json:"command"`
	WorkingDirectory string `json:"workingDirectory"`
	ExitCode         int    `json:"exitCode"`
	Stdout           string `json:"stdout,omitempty"`
	Stderr           string `json:"stderr,omitempty"`
}

type ShellStream struct {
	Start    *ShellStreamStart  `json:"start,omitempty"`
	Stdout   *ShellStreamOutput `json:"stdout,omitempty"`
	Stderr   *ShellStreamOutput `json:"stderr,omitempty"`
	Exit     *ShellStreamExit   `json:"exit,omitempty"`
	Rejected *ShellRejected     `json:"rejected,omitempty"`
}

type ShellStreamStart struct {
	Command string `json:"command,omitempty"`
}

type ShellStreamOutput struct {
	Data string `json:"data"`
}

type ShellStreamExit struct {
	Code uint32 `json:"code"`
	Cwd  string `json:"cwd"`
}

type ShellRejected struct {
	Command          string `json:"command,omitempty"`
	WorkingDirectory string `json:"workingDirectory,omitempty"`
	Reason           string `json:"reason"`
}

type ReadResult struct {
	Success  *ReadSuccess  `json:"success,omitempty"`
	Error    *ReadError    `json:"error,omitempty"`
	Rejected *PathRejected `json:"rejected,omitempty"`
}

type ReadSuccess struct {
	Path         string `json:"path"`
	Content      string `json:"content,omitempty"`
	Data         string `json:"data,omitempty"`
	TotalLines   int    `json:"totalLines,omitempty"`
	FileSize     int64  `json:"fileSize,omitempty"`
	RangeApplied bool   `json:"rangeApplied,omitempty"`
	Redacted     bool   `json:"redacted,omitempty"`
}

type ReadError struct {
	Path  string `json:"path"`
	Error string `json:"error"`
}

type WriteResult struct {
	Rejected *PathRejected `json:"rejected,omitempty"`
}

type PathRejected struct {
	Path   string `json:"path,omitempty"`
	Reason string `json:"reason"`
}

type GenericRejected struct {
	Rejected *ReasonOnly `json:"rejected,omitempty"`
}

type ReasonOnly struct {
	Reason string `json:"reason"`
}

type GenericErrorResult struct {
	Error *ErrorOnly `json:"error,omitempty"`
}

type ErrorOnly struct {
	Error string `json:"error"`
}

// KvServerMessage asks the client to store or retrieve an opaque conversation blob.
type KvServerMessage struct {
	ID          uint32       `json:"id"`
	GetBlobArgs *GetBlobArgs `json:"getBlobArgs,omitempty"`
	SetBlobArgs *SetBlobArgs `json:"setBlobArgs,omitempty"`
}

type GetBlobArgs struct {
	BlobID string `json:"blobId"`
}

type SetBlobArgs struct {
	BlobID   string `json:"blobId"`
	BlobData string `json:"blobData"`
}

// KvClientMessage replies to KvServerMessage.
type KvClientMessage struct {
	ID            uint32         `json:"id"`
	GetBlobResult *GetBlobResult `json:"getBlobResult,omitempty"`
	SetBlobResult *SetBlobResult `json:"setBlobResult,omitempty"`
}

type GetBlobResult struct {
	BlobData string `json:"blobData,omitempty"`
}

type SetBlobResult struct{}

// ConnectError represents an error returned in a Connect unary response or end-stream frame.
type ConnectError struct {
	Code    string `json:"code"`
	Message string `json:"message"`
}

func (e *ConnectError) Error() string {
	if e == nil {
		return ""
	}
	if e.Code == "" {
		return e.Message
	}
	return fmt.Sprintf("cursor connect error (%s): %s", e.Code, e.Message)
}

type connectEndStream struct {
	Error *ConnectError `json:"error,omitempty"`
}
