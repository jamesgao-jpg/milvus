package segcore

/*
#cgo pkg-config: milvus_core

#include "segcore/plan_c.h"
#include "segcore/segment_c.h"
#include "segcore/search_result_export_c.h"
*/
import "C"

import (
	"github.com/milvus-io/milvus/pkg/v3/proto/segcorepb"
)

type SearchResult struct {
	cSearchResult C.CSearchResult
}

func (r *SearchResult) Release() {
	C.DeleteSearchResult(r.cSearchResult)
	r.cSearchResult = nil
}

// SearchResultMetadata is the post-search information attached to a
// SearchResult: group-by configuration plus accumulated storage cost.
// All fields are populated by a single CGO call (GetMetadata).
type SearchResultMetadata struct {
	HasGroupBy bool
	// GroupSize is meaningful only when HasGroupBy is true; 0 otherwise.
	GroupSize   int64
	StorageCost StorageCost
}

// GetMetadata returns the post-search metadata for this SearchResult. Storage
// cost is incremented by the segment search itself, by Arrow stream export
// when reading extra fields, and by FillOutputFieldsOrdered during late
// materialization — call this after all those phases complete.
func (r *SearchResult) GetMetadata() SearchResultMetadata {
	var has C.bool
	var gs, remote, total C.int64_t
	C.GetSearchResultMetadata(r.cSearchResult, &has, &gs, &remote, &total)
	return SearchResultMetadata{
		HasGroupBy: bool(has),
		GroupSize:  int64(gs),
		StorageCost: StorageCost{
			ScannedRemoteBytes: int64(remote),
			ScannedTotalBytes:  int64(total),
		},
	}
}

// ValidCount returns the count of rows that pass the filter (for two-stage search).
// Returns -1 if not set (normal search mode).
func (r *SearchResult) ValidCount() int64 {
	return int64(C.GetSearchResultValidCount(r.cSearchResult))
}

// SearchResultDiagStats carries opt-in native resource lifecycle diagnostics for Batch SearchResult.
type SearchResultDiagStats struct {
	ResultBytes          int64
	FilterBitsetBytes    int64
	RetainedIterBytes    int64
	RetainedIterCount    int64
	RetainedResourcePins int64
	IndexIdentity        uint64
	IndexIsCachedSlot    bool
	IndexUsedPinCells    bool
	ReadLeaseHeld        bool
	ReadSnapshotHeld     bool
	HitsProduced         int64
	GroupByPulledCount   int64
	GroupByPeakMapBytes  int64
	CandidatesExamined   int64
	RefineExamined       int64
	IOCount              int64
}

func (r *SearchResult) GetDiagStats() SearchResultDiagStats {
	if r == nil || r.cSearchResult == nil {
		return SearchResultDiagStats{}
	}
	var cStats C.CSearchResultDiagStats
	C.GetSearchResultDiagStats(r.cSearchResult, &cStats)
	return SearchResultDiagStats{
		ResultBytes:          int64(cStats.result_bytes),
		FilterBitsetBytes:    int64(cStats.filter_bitset_bytes),
		RetainedIterBytes:    int64(cStats.retained_iter_bytes),
		RetainedIterCount:    int64(cStats.retained_iter_count),
		RetainedResourcePins: int64(cStats.retained_resource_pins),
		IndexIdentity:        uint64(cStats.index_identity),
		IndexIsCachedSlot:    bool(cStats.index_is_cached_slot),
		IndexUsedPinCells:    bool(cStats.index_used_pin_cells),
		ReadLeaseHeld:        bool(cStats.read_lease_held),
		ReadSnapshotHeld:     bool(cStats.read_snapshot_held),
		HitsProduced:         int64(cStats.hits_produced),
		GroupByPulledCount:   int64(cStats.groupby_pulled_count),
		GroupByPeakMapBytes:  int64(cStats.groupby_peak_map_bytes),
		CandidatesExamined:   int64(cStats.candidates_examined),
		RefineExamined:       int64(cStats.refine_examined),
		IOCount:              int64(cStats.io_count),
	}
}

type RetrieveResult struct {
	cRetrieveResult *C.CRetrieveResult
}

func (r *RetrieveResult) GetResult() (*segcorepb.RetrieveResults, error) {
	retrieveResult := new(segcorepb.RetrieveResults)
	if err := unmarshalCProto(r.cRetrieveResult, retrieveResult); err != nil {
		return nil, err
	}
	return retrieveResult, nil
}

func (r *RetrieveResult) Release() {
	C.DeleteRetrieveResult(r.cRetrieveResult)
	r.cRetrieveResult = nil
}

type InsertResult struct {
	InsertedRows int64
}

type DeleteResult struct{}

type LoadFieldDataResult struct{}
