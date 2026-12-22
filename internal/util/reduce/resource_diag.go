// Licensed to the LF AI & Data foundation under one
// or more contributor license agreements. See the NOTICE file
// distributed with this work for additional information
// regarding copyright ownership. The ASF licenses this file
// to you under the Apache License, Version 2.0 (the
// "License"); you may not use this file except in compliance
// with the License. You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

package reduce

import (
	"context"
	"encoding/json"
	"strconv"
	"sync"
	"sync/atomic"
	"time"

	"google.golang.org/grpc/metadata"

	"github.com/milvus-io/milvus/pkg/v3/mlog"
)

const (
	DiagTraceIDMetadataKey          = "diag-trace-id"
	DiagDelayMsMetadataKey          = "diag-delay-ms"
	DiagDelayTargetQNMetadataKey    = "diag-delay-target-qn"
	DiagCancelAfterChunkMetadataKey = "diag-cancel-after-chunk"
	DiagAttemptMetadataKey          = "diag-attempt"
	DiagVChannelMetadataKey         = "diag-vchannel"
)

// ResourceDiagConfig carries opt-in per-request resource lifecycle diagnostics.
// When TraceID is empty, all diagnostic hooks are no-ops.
type ResourceDiagConfig struct {
	TraceID          string
	DelayMs          int64
	DelayTargetQN    string
	CancelAfterChunk int64
	Attempt          int
	VChannel         string
}

func (c ResourceDiagConfig) Enabled() bool {
	return c.TraceID != ""
}

// QNLiveSnapshot reports process-wide live resource reference counts on a QN.
type QNLiveSnapshot struct {
	OpenSegmentIterators int64 `json:"open_segment_iterators"`
	ActiveReaderPins     int64 `json:"active_reader_pins"`
	ActivePtrLocks       int64 `json:"active_ptr_locks"`
	ActiveHandles        int64 `json:"active_handles"`
	ActiveBatchResults   int64 `json:"active_batch_results"`
}

var (
	GlobalOpenSegmentIterators atomic.Int64
	GlobalActiveReaderPins     atomic.Int64
	GlobalActivePtrLocks       atomic.Int64
	GlobalActiveHandles        atomic.Int64
	GlobalActiveBatchResults   atomic.Int64
)

func SnapshotQNLive() QNLiveSnapshot {
	return QNLiveSnapshot{
		OpenSegmentIterators: GlobalOpenSegmentIterators.Load(),
		ActiveReaderPins:     GlobalActiveReaderPins.Load(),
		ActivePtrLocks:       GlobalActivePtrLocks.Load(),
		ActiveHandles:        GlobalActiveHandles.Load(),
		ActiveBatchResults:   GlobalActiveBatchResults.Load(),
	}
}

type (
	resourceDiagCfgCtxKey   struct{}
	qnResourceDiagCtxKey    struct{}
	proxyResourceDiagCtxKey struct{}
	beforeCreditHookCtxKey  struct{}
)

func WithResourceDiagConfig(ctx context.Context, cfg ResourceDiagConfig) context.Context {
	if !cfg.Enabled() {
		return ctx
	}
	if ctx == nil {
		ctx = context.Background()
	}
	return context.WithValue(ctx, resourceDiagCfgCtxKey{}, cfg)
}

func ResourceDiagConfigFromContext(ctx context.Context) ResourceDiagConfig {
	if ctx == nil {
		return ResourceDiagConfig{}
	}
	cfg, _ := ctx.Value(resourceDiagCfgCtxKey{}).(ResourceDiagConfig)
	return cfg
}

func AppendResourceDiagOutgoingMetadata(ctx context.Context, cfg ResourceDiagConfig) context.Context {
	if !cfg.Enabled() {
		return ctx
	}
	kv := []string{
		DiagTraceIDMetadataKey, cfg.TraceID,
		DiagAttemptMetadataKey, strconv.Itoa(cfg.Attempt),
	}
	if cfg.VChannel != "" {
		kv = append(kv, DiagVChannelMetadataKey, cfg.VChannel)
	}
	if cfg.DelayMs > 0 {
		kv = append(kv, DiagDelayMsMetadataKey, strconv.FormatInt(cfg.DelayMs, 10))
	}
	if cfg.DelayTargetQN != "" {
		kv = append(kv, DiagDelayTargetQNMetadataKey, cfg.DelayTargetQN)
	}
	if cfg.CancelAfterChunk > 0 {
		kv = append(kv, DiagCancelAfterChunkMetadataKey, strconv.FormatInt(cfg.CancelAfterChunk, 10))
	}
	return metadata.AppendToOutgoingContext(ctx, kv...)
}

func IncomingResourceDiagConfig(ctx context.Context) ResourceDiagConfig {
	if ctx == nil {
		return ResourceDiagConfig{}
	}
	vals := metadata.ValueFromIncomingContext(ctx, DiagTraceIDMetadataKey)
	if len(vals) == 0 || vals[0] == "" {
		return ResourceDiagConfig{}
	}
	out := ResourceDiagConfig{TraceID: vals[0]}
	if v := metadata.ValueFromIncomingContext(ctx, DiagAttemptMetadataKey); len(v) > 0 {
		if n, err := strconv.Atoi(v[0]); err == nil {
			out.Attempt = n
		}
	}
	if v := metadata.ValueFromIncomingContext(ctx, DiagVChannelMetadataKey); len(v) > 0 {
		out.VChannel = v[0]
	}
	if v := metadata.ValueFromIncomingContext(ctx, DiagDelayMsMetadataKey); len(v) > 0 {
		if n, err := strconv.ParseInt(v[0], 10, 64); err == nil && n > 0 {
			out.DelayMs = n
		}
	}
	if v := metadata.ValueFromIncomingContext(ctx, DiagDelayTargetQNMetadataKey); len(v) > 0 {
		out.DelayTargetQN = v[0]
	}
	if v := metadata.ValueFromIncomingContext(ctx, DiagCancelAfterChunkMetadataKey); len(v) > 0 {
		if n, err := strconv.ParseInt(v[0], 10, 64); err == nil && n > 0 {
			out.CancelAfterChunk = n
		}
	}
	return out
}

// WithBeforeCreditHook attaches a callback invoked on Proxy outside sendMu
// immediately before sending credit #2+ on a SearchOnViewStream RPC.
func WithBeforeCreditHook(ctx context.Context, fn func(creditNum int)) context.Context {
	if fn == nil {
		return ctx
	}
	if ctx == nil {
		ctx = context.Background()
	}
	return context.WithValue(ctx, beforeCreditHookCtxKey{}, fn)
}

func BeforeCreditHookFromContext(ctx context.Context) func(creditNum int) {
	if ctx == nil {
		return nil
	}
	fn, _ := ctx.Value(beforeCreditHookCtxKey{}).(func(creditNum int))
	return fn
}

// DiagEvent records one monotonic-timestamped lifecycle or memory event.
type DiagEvent struct {
	TUs                int64  `json:"t_us"`
	Kind               string `json:"kind"`
	SegID              int64  `json:"seg_id,omitempty"`
	QIdx               int    `json:"q_idx,omitempty"`
	PullNo             int    `json:"pull_no,omitempty"`
	IsPrefill          bool   `json:"is_prefill,omitempty"`
	ChunkNo            int    `json:"chunk_no,omitempty"`
	Worker             string `json:"worker,omitempty"`
	VChannel           string `json:"vchannel,omitempty"`
	DurUs              int64  `json:"dur_us,omitempty"`
	IterBytes          int64  `json:"iter_b,omitempty"`
	GroupBytes         int64  `json:"grp_b,omitempty"`
	FilterMetaBytes    int64  `json:"flt_b,omitempty"`
	BatchResultBytes   int64  `json:"batch_res_b,omitempty"`
	QNBufBytes         int64  `json:"qn_buf_b,omitempty"`
	ProxyBufBytes      int64  `json:"proxy_buf_b,omitempty"`
	Pulled             int64  `json:"pulled,omitempty"`
	Accepted           int64  `json:"accepted,omitempty"`
	CandExamined       int64  `json:"cand_ex,omitempty"`
	RefineExamined     int64  `json:"ref_ex,omitempty"`
	IOCount            int64  `json:"io_cnt,omitempty"`
	IterAlive          *bool  `json:"iter_alive,omitempty"`
	ReaderAlive        *bool  `json:"rdr_alive,omitempty"`
	QueryStateReleased bool   `json:"qs_rel,omitempty"`
	IdxID              uint64 `json:"idx_id,omitempty"`
	IdxCached          bool   `json:"idx_cached,omitempty"`
	IdxPinCells        bool   `json:"idx_pin_cells,omitempty"`
	ReadLease          bool   `json:"read_lease,omitempty"`
	Note               string `json:"note,omitempty"`
}

func BoolPtr(v bool) *bool { return &v }

type QNSegmentDiagSummary struct {
	SegID                 int64  `json:"seg_id"`
	Pulls                 int64  `json:"pulls"`
	DemandPulls           int64  `json:"demand_pulls"`
	PrefillPulls          int64  `json:"prefill_pulls"`
	PulledCandidates      int64  `json:"pulled_candidates"`
	CandExamined          int64  `json:"cand_examined"`
	RefineExamined        int64  `json:"refine_examined"`
	IOCount               int64  `json:"io_count"`
	HitsReturnedToQN      int64  `json:"hits_returned_to_qn"`
	HitsMerged            int64  `json:"hits_merged"`
	PrefillDiscardedHits  int64  `json:"prefill_discarded_hits"`
	ChildBufDiscardedHits int64  `json:"child_buf_discarded_hits"`
	Exhausted             bool   `json:"exhausted"`
	QueryStateReleasedUs  int64  `json:"qs_released_us,omitempty"`
	ChildEOFUs            int64  `json:"child_eof_us,omitempty"`
	OpenStartUs           int64  `json:"open_start_us,omitempty"`
	OpenEndUs             int64  `json:"open_end_us,omitempty"`
	FirstPullStartUs      int64  `json:"first_pull_start_us,omitempty"`
	LastPullEndUs         int64  `json:"last_pull_end_us,omitempty"`
	IterCloseStartUs      int64  `json:"iter_close_start_us,omitempty"`
	IterCloseEndUs        int64  `json:"iter_close_end_us,omitempty"`
	PtrLockPinUs          int64  `json:"ptrlock_pin_us,omitempty"`
	PtrLockUnpinUs        int64  `json:"ptrlock_unpin_us,omitempty"`
	HandleReleaseUs       int64  `json:"handle_release_us,omitempty"`
	IdxID                 uint64 `json:"idx_id,omitempty"`
	IdxCached             bool   `json:"idx_cached,omitempty"`
	IdxPinCells           bool   `json:"idx_pin_cells,omitempty"`
	PeakIterBytes         int64  `json:"peak_iter_b"`
	PeakGroupBytes        int64  `json:"peak_grp_b"`
	PeakFilterMetaBytes   int64  `json:"peak_flt_b"`
	PeakBatchResultBytes  int64  `json:"peak_batch_res_b"`
	RetainedIterCount     int64  `json:"retained_iter_cnt,omitempty"`
	RetainedResourcePins  int64  `json:"retained_res_pins,omitempty"`
	ReadLeaseHeld         bool   `json:"read_lease_held,omitempty"`
}

// QNResourceDiag collects monotonic lifecycle and byte events for one QN RPC.
type QNResourceDiag struct {
	TraceID        string                          `json:"trace_id"`
	MsgID          int64                           `json:"msg_id"`
	Attempt        int                             `json:"attempt"`
	VChannel       string                          `json:"vchannel"`
	QNID           int64                           `json:"qn_id"`
	Mode           string                          `json:"mode"`
	TopK           int64                           `json:"topk"`
	NQ             int64                           `json:"nq"`
	BatchSize      int64                           `json:"batch_size,omitempty"`
	Prefill        bool                            `json:"prefill,omitempty"`
	SelectedSegIDs []int64                         `json:"selected_seg_ids"`
	TotalDurUs     int64                           `json:"total_dur_us"`
	GateWaitUs     int64                           `json:"gate_wait_us"`
	RecvUs         int64                           `json:"recv_us"`
	SendUs         int64                           `json:"send_us"`
	EmittedChunks  int64                           `json:"emitted_chunks"`
	ExitReason     string                          `json:"exit_reason"`
	Segments       map[int64]*QNSegmentDiagSummary `json:"segments"`
	Events         []DiagEvent                     `json:"events"`
	PostCloseLive  QNLiveSnapshot                  `json:"post_close_live"`

	t0        time.Time
	mu        sync.Mutex
	flushed   bool
	nextPullP map[int64]bool // marks whether the next pull on segID was started by prefill
}

func NewQNResourceDiag(cfg ResourceDiagConfig, msgID, qnID, topK, nq int64, mode string) *QNResourceDiag {
	return &QNResourceDiag{
		TraceID:   cfg.TraceID,
		MsgID:     msgID,
		Attempt:   cfg.Attempt,
		VChannel:  cfg.VChannel,
		QNID:      qnID,
		Mode:      mode,
		TopK:      topK,
		NQ:        nq,
		Segments:  make(map[int64]*QNSegmentDiagSummary, 32),
		Events:    make([]DiagEvent, 0, 256),
		t0:        time.Now(),
		nextPullP: make(map[int64]bool, 32),
	}
}

func WithQNResourceDiag(ctx context.Context, d *QNResourceDiag) context.Context {
	if d == nil {
		return ctx
	}
	return context.WithValue(ctx, qnResourceDiagCtxKey{}, d)
}

func QNResourceDiagFromContext(ctx context.Context) *QNResourceDiag {
	if ctx == nil {
		return nil
	}
	d, _ := ctx.Value(qnResourceDiagCtxKey{}).(*QNResourceDiag)
	return d
}

func (d *QNResourceDiag) NowUs() int64 {
	return time.Since(d.t0).Microseconds()
}

func (d *QNResourceDiag) segLocked(segID int64) *QNSegmentDiagSummary {
	s, ok := d.Segments[segID]
	if !ok {
		s = &QNSegmentDiagSummary{SegID: segID}
		d.Segments[segID] = s
	}
	return s
}

func (d *QNResourceDiag) MarkNextPullPrefill(segID int64, isPrefill bool) {
	d.mu.Lock()
	d.nextPullP[segID] = isPrefill
	d.mu.Unlock()
}

func (d *QNResourceDiag) ConsumeNextPullPrefill(segID int64) bool {
	d.mu.Lock()
	v := d.nextPullP[segID]
	delete(d.nextPullP, segID)
	d.mu.Unlock()
	return v
}

func (d *QNResourceDiag) AddEvent(ev DiagEvent) {
	d.mu.Lock()
	if ev.TUs == 0 {
		ev.TUs = d.NowUs()
	}
	d.Events = append(d.Events, ev)
	d.mu.Unlock()
}

func (d *QNResourceDiag) UpdateSegment(segID int64, fn func(s *QNSegmentDiagSummary, nowUs int64)) {
	d.mu.Lock()
	nowUs := d.NowUs()
	fn(d.segLocked(segID), nowUs)
	d.mu.Unlock()
}

func (d *QNResourceDiag) SetMeta(fn func(d *QNResourceDiag)) {
	d.mu.Lock()
	fn(d)
	d.mu.Unlock()
}

func (d *QNResourceDiag) Flush(ctx context.Context) {
	d.mu.Lock()
	if d.flushed {
		d.mu.Unlock()
		return
	}
	d.flushed = true
	d.TotalDurUs = d.NowUs()
	d.PostCloseLive = SnapshotQNLive()
	raw, err := json.Marshal(d)
	d.mu.Unlock()
	if err != nil {
		mlog.Warn(ctx, "RESOURCE_DIAG_QN marshal failed", mlog.Err(err))
		return
	}
	mlog.Info(ctx, "RESOURCE_DIAG_QN", mlog.String("trace_id", d.TraceID), mlog.String("payload", string(raw)))
}

type ProxyWorkerDiagSummary struct {
	Worker           string `json:"worker"`
	VChannel         string `json:"vchannel"`
	ChunksReceived   int64  `json:"chunks_received"`
	HitsReceived     int64  `json:"hits_received"`
	WireBytes        int64  `json:"wire_bytes"`
	CreditsSent      int64  `json:"credits_sent"`
	DelayRequestedMs int64  `json:"delay_requested_ms,omitempty"`
	DelayActualUs    int64  `json:"delay_actual_us,omitempty"`
	CanceledInDelay  bool   `json:"canceled_in_delay,omitempty"`
}

// ProxyResourceDiag collects monotonic lifecycle and buffer events on Proxy.
type ProxyResourceDiag struct {
	TraceID          string                             `json:"trace_id"`
	MsgID            int64                              `json:"msg_id"`
	Attempt          int                                `json:"attempt"`
	ModeSelected     string                             `json:"mode_selected"`
	TopK             int64                              `json:"topk"`
	NQ               int64                              `json:"nq"`
	BatchSize        int64                              `json:"batch_size,omitempty"`
	Prefill          bool                               `json:"prefill,omitempty"`
	DelayMs          int64                              `json:"delay_ms,omitempty"`
	DelayTargetQN    string                             `json:"delay_target_qn,omitempty"`
	DelayFiredWorker string                             `json:"delay_fired_worker,omitempty"`
	CancelAfterChunk int64                              `json:"cancel_after_chunk,omitempty"`
	TotalDurUs       int64                              `json:"total_dur_us"`
	Outcome          string                             `json:"outcome"`
	Workers          map[string]*ProxyWorkerDiagSummary `json:"workers"`
	Events           []DiagEvent                        `json:"events"`

	t0         time.Time
	mu         sync.Mutex
	delayClaim atomic.Bool
	flushed    bool
	bufSources map[string]int64
}

func NewProxyResourceDiag(cfg ResourceDiagConfig, msgID, topK, nq int64, mode string) *ProxyResourceDiag {
	return &ProxyResourceDiag{
		TraceID:          cfg.TraceID,
		MsgID:            msgID,
		Attempt:          cfg.Attempt,
		ModeSelected:     mode,
		TopK:             topK,
		NQ:               nq,
		DelayMs:          cfg.DelayMs,
		DelayTargetQN:    cfg.DelayTargetQN,
		CancelAfterChunk: cfg.CancelAfterChunk,
		Workers:          make(map[string]*ProxyWorkerDiagSummary, 8),
		Events:           make([]DiagEvent, 0, 256),
		t0:               time.Now(),
		bufSources:       make(map[string]int64, 8),
	}
}

func WithProxyResourceDiag(ctx context.Context, d *ProxyResourceDiag) context.Context {
	if d == nil {
		return ctx
	}
	return context.WithValue(ctx, proxyResourceDiagCtxKey{}, d)
}

func ProxyResourceDiagFromContext(ctx context.Context) *ProxyResourceDiag {
	if ctx == nil {
		return nil
	}
	d, _ := ctx.Value(proxyResourceDiagCtxKey{}).(*ProxyResourceDiag)
	return d
}

func (d *ProxyResourceDiag) NowUs() int64 {
	return time.Since(d.t0).Microseconds()
}

func (d *ProxyResourceDiag) TryClaimDelay(worker string) bool {
	if d.DelayMs <= 0 {
		return false
	}
	if d.DelayTargetQN != "" && d.DelayTargetQN != "first_multi_chunk" && d.DelayTargetQN != worker {
		return false
	}
	if d.delayClaim.CompareAndSwap(false, true) {
		d.mu.Lock()
		d.DelayFiredWorker = worker
		d.mu.Unlock()
		return true
	}
	return false
}

func (d *ProxyResourceDiag) UpdateWorker(worker, vchannel string, fn func(w *ProxyWorkerDiagSummary)) {
	d.mu.Lock()
	w, ok := d.Workers[worker]
	if !ok {
		w = &ProxyWorkerDiagSummary{Worker: worker, VChannel: vchannel}
		d.Workers[worker] = w
	}
	fn(w)
	d.mu.Unlock()
}

func (d *ProxyResourceDiag) SetBufferSourceBytes(source string, bytes int64) {
	d.mu.Lock()
	d.bufSources[source] = bytes
	var total int64
	for _, b := range d.bufSources {
		total += b
	}
	d.Events = append(d.Events, DiagEvent{
		TUs:           d.NowUs(),
		Kind:          "proxy_buf",
		ProxyBufBytes: total,
		Note:          source,
	})
	d.mu.Unlock()
}

func (d *ProxyResourceDiag) AddEvent(ev DiagEvent) {
	d.mu.Lock()
	if ev.TUs == 0 {
		ev.TUs = d.NowUs()
	}
	d.Events = append(d.Events, ev)
	d.mu.Unlock()
}

func (d *ProxyResourceDiag) SetOutcome(outcome string) {
	d.mu.Lock()
	d.Outcome = outcome
	d.mu.Unlock()
}

func (d *ProxyResourceDiag) Flush(ctx context.Context) {
	d.mu.Lock()
	if d.flushed {
		d.mu.Unlock()
		return
	}
	d.flushed = true
	d.TotalDurUs = d.NowUs()
	raw, err := json.Marshal(d)
	d.mu.Unlock()
	if err != nil {
		mlog.Warn(ctx, "RESOURCE_DIAG_PROXY marshal failed", mlog.Err(err))
		return
	}
	mlog.Info(ctx, "RESOURCE_DIAG_PROXY", mlog.String("trace_id", d.TraceID), mlog.String("payload", string(raw)))
}
