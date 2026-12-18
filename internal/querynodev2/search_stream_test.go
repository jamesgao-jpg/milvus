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

package querynodev2

import (
	"context"
	"errors"
	"io"
	"net"
	"sync/atomic"
	"testing"
	"time"

	"github.com/bytedance/mockey"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"google.golang.org/grpc"
	"google.golang.org/grpc/credentials/insecure"
	"google.golang.org/grpc/test/bufconn"
	"google.golang.org/protobuf/proto"

	"github.com/milvus-io/milvus-proto/go-api/v3/schemapb"
	"github.com/milvus-io/milvus/internal/util/queryutil"
	searchreducestream "github.com/milvus-io/milvus/internal/util/searchutil/reduce_stream"
	"github.com/milvus-io/milvus/internal/util/wrappers"
	"github.com/milvus-io/milvus/pkg/v3/proto/internalpb"
	"github.com/milvus-io/milvus/pkg/v3/proto/querypb"
	"github.com/milvus-io/milvus/pkg/v3/util/merr"
	"github.com/milvus-io/milvus/pkg/v3/util/resource"
	"github.com/milvus-io/milvus/pkg/v3/util/typeutil"
)

func TestReduceStreamRPC(t *testing.T) {
	node := &QueryNode{}
	patch := mockey.Mock((*QueryNode).searchRequest).To(func(_ *QueryNode, _ context.Context, req *querypb.SearchRequest, chunkBytes int32, send func(*internalpb.SearchResults) error) (*internalpb.SearchResults, error) {
		assert.Equal(t, []string{"a"}, req.GetDmlChannels())
		assert.EqualValues(t, 1, req.GetTotalChannelNum())
		if req.GetReq().GetIsAdvanced() {
			// A non-streamable Hybrid request falls back to buffered node.Search.
			assert.Zero(t, chunkBytes)
			assert.Nil(t, send)
			return &internalpb.SearchResults{IsAdvanced: true, ScannedTotalBytes: 7, SubResults: []*internalpb.SubSearchResults{{NumQueries: 1, TopK: 2}}}, nil
		}
		assert.EqualValues(t, 1, chunkBytes)
		if req.GetReq().GetCollectionID() == 42 {
			return &internalpb.SearchResults{Status: merr.Status(merr.WrapErrCollectionNotLoaded(42))}, nil
		}
		ids := &schemapb.IDs{}
		typeutil.AppendPKs(ids, int64(2))
		typeutil.AppendPKs(ids, int64(3))
		return &internalpb.SearchResults{
			Status: merr.Success(), MetricType: "IP", ChannelsMvcc: map[string]uint64{"a": 10},
			ResultData: &schemapb.SearchResultData{NumQueries: 1, TopK: 2, Topks: []int64{2}, Scores: []float32{1, 0.5}, Ids: ids},
		}, nil
	}).Build()
	defer patch.UnPatch()

	listener := bufconn.Listen(1 << 16)
	server := grpc.NewServer()
	querypb.RegisterQueryNodeServer(server, node)
	go server.Serve(listener)
	defer server.Stop()

	conn, err := grpc.NewClient("passthrough:///querynode",
		grpc.WithTransportCredentials(insecure.NewCredentials()),
		grpc.WithContextDialer(func(ctx context.Context, _ string) (net.Conn, error) {
			return listener.DialContext(ctx)
		}))
	require.NoError(t, err)
	defer conn.Close()

	ctx, cancel := context.WithTimeout(context.Background(), 3*time.Second)
	defer cancel()
	client := querypb.NewQueryNodeClient(conn)
	open := func(collectionID int64) querypb.QueryNode_SearchStreamClient {
		stream, err := client.SearchStream(ctx)
		require.NoError(t, err)
		require.NoError(t, stream.Send(&querypb.SearchStreamRequest{
			ChunkBytes: 1,
			Request: &querypb.SearchRequest{
				Req:         &internalpb.SearchRequest{CollectionID: collectionID, Nq: 1, Topk: 2},
				DmlChannels: []string{"a"}, TotalChannelNum: 1,
			},
		}))
		require.NoError(t, stream.CloseSend())
		return stream
	}

	stream := open(1)
	for i, id := range []int64{2, 3} {
		chunk, err := stream.Recv()
		require.NoError(t, err)
		require.True(t, merr.Ok(chunk.GetStatus()))
		require.Equal(t, []int64{id}, chunk.GetResultData().GetIds().GetIntId().GetData())
		if i == 0 {
			require.EqualValues(t, 10, chunk.GetChannelsMvcc()["a"])
		} else {
			require.Empty(t, chunk.GetChannelsMvcc())
		}
	}
	_, err = stream.Recv()
	require.ErrorIs(t, err, io.EOF)

	legacy, err := client.SearchStream(ctx)
	require.NoError(t, err)
	require.NoError(t, legacy.Send(&querypb.SearchStreamRequest{ChunkBytes: 1, Request: &querypb.SearchRequest{
		DmlChannels: []string{"a"}, TotalChannelNum: 1, Req: &internalpb.SearchRequest{IsAdvanced: true},
	}}))
	require.NoError(t, legacy.CloseSend())
	first, err := legacy.Recv()
	require.NoError(t, err)
	require.Len(t, first.GetSubResults(), 1)
	require.EqualValues(t, 7, first.GetScannedTotalBytes())
	_, err = legacy.Recv()
	require.ErrorIs(t, err, io.EOF)

	failed := open(42)
	chunk, err := failed.Recv()
	require.NoError(t, err)
	require.ErrorIs(t, merr.Error(chunk.GetStatus()), merr.ErrCollectionNotLoaded)
	_, err = failed.Recv()
	require.ErrorIs(t, err, io.EOF)

	workerPatch := mockey.Mock((*QueryNode).SearchSegments).To(func(_ *QueryNode, _ context.Context, req *querypb.SearchRequest) (*internalpb.SearchResults, error) {
		assert.Equal(t, querypb.DataScope_Historical, req.GetScope())
		assert.Equal(t, []int64{7, 8}, req.GetSegmentIDs())
		ids := &schemapb.IDs{}
		typeutil.AppendPKs(ids, int64(4))
		typeutil.AppendPKs(ids, int64(5))
		return &internalpb.SearchResults{
			Status: merr.Success(), NumQueries: 1, TopK: 2,
			ResultData: &schemapb.SearchResultData{NumQueries: 1, TopK: 2, Topks: []int64{2}, Scores: []float32{1, 0.5}, Ids: ids},
		}, nil
	}).Build()
	defer workerPatch.UnPatch()

	worker, err := searchreducestream.OpenWorkerSearchStream(ctx, client, &querypb.SearchRequest{
		Req:         &internalpb.SearchRequest{Nq: 1, Topk: 2},
		DmlChannels: []string{"a"}, Scope: querypb.DataScope_Historical, SegmentIDs: []int64{7, 8},
	}, 1)
	require.NoError(t, err)
	defer worker.Close()
	for _, id := range []int64{4, 5} {
		chunk, err := worker.Recv()
		require.NoError(t, err)
		require.Equal(t, []int64{id}, chunk.GetResultData().GetIds().GetIntId().GetData())
	}
	_, err = worker.Recv()
	require.ErrorIs(t, err, io.EOF)

	queryResult := &internalpb.RetrieveResults{Ids: &schemapb.IDs{}, MvccTimestamp: 23, AllRetrieveCount: 7}
	for _, id := range []int64{10, 20} {
		typeutil.AppendPKs(queryResult.Ids, id)
	}
	queryResult.FieldsData = []*schemapb.FieldData{{
		FieldId: 101, Type: schemapb.DataType_Int64,
		Field: &schemapb.FieldData_Scalars{Scalars: &schemapb.ScalarField{
			Data: &schemapb.ScalarField_LongData{LongData: &schemapb.LongArray{Data: []int64{10, 20}}},
		}},
	}}
	queryPatch := mockey.Mock((*QueryNode).queryRequest).To(func(_ *QueryNode, _ context.Context, req *querypb.QueryRequest, chunkBytes int32, send func(*internalpb.RetrieveResults) error) (*internalpb.RetrieveResults, error) {
		assert.EqualValues(t, 1, chunkBytes)
		return queryResult, nil
	}).Build()
	defer queryPatch.UnPatch()
	queryWorkerPatch := mockey.Mock((*QueryNode).QuerySegments).To(func(_ *QueryNode, _ context.Context, req *querypb.QueryRequest) (*internalpb.RetrieveResults, error) {
		assert.Equal(t, []int64{7, 8}, req.GetSegmentIDs())
		return queryResult, nil
	}).Build()
	defer queryWorkerPatch.UnPatch()

	for _, asWorker := range []bool{false, true} {
		first, stream, err := queryutil.OpenQueryReduceStream(ctx, client, &querypb.QueryRequest{
			Req: &internalpb.RetrieveRequest{}, DmlChannels: []string{"a"}, SegmentIDs: []int64{7, 8},
		}, 1, asWorker)
		require.NoError(t, err)
		require.EqualValues(t, 23, first.GetMvccTimestamp())
		for i, id := range []int64{10, 20} {
			chunk, err := stream.Recv()
			require.NoError(t, err)
			require.Equal(t, []int64{id}, chunk.GetIds().GetIntId().GetData())
			require.Equal(t, []int64{id}, chunk.GetFieldsData()[0].GetScalars().GetLongData().GetData())
			if i == 0 {
				require.EqualValues(t, 7, chunk.GetAllRetrieveCount())
			} else {
				require.Zero(t, chunk.GetAllRetrieveCount())
			}
		}
		_, err = stream.Recv()
		require.ErrorIs(t, err, io.EOF)
		require.NoError(t, stream.Close())
	}
}

func TestLocalWorkerReduceStreamDirect(t *testing.T) {
	node := &QueryNode{}
	local := NewLocalWorker(node)
	ctx := context.Background()

	searchData := &schemapb.SearchResultData{
		NumQueries: 1, TopK: 2, Topks: []int64{2}, Scores: []float32{0.9, 0.5},
		Ids: &schemapb.IDs{IdField: &schemapb.IDs_IntId{IntId: &schemapb.LongArray{Data: []int64{7, 8}}}},
	}
	blob, err := proto.Marshal(searchData)
	require.NoError(t, err)
	searchReleased := 0
	searchPatch := mockey.Mock((*QueryNode).SearchSegments).To(func(_ *QueryNode, _ context.Context, _ *querypb.SearchRequest) (*internalpb.SearchResults, error) {
		res := &internalpb.SearchResults{Status: merr.Success(), NumQueries: 1, TopK: 2, SlicedBlob: blob, SlicedNumCount: 1}
		resource.MsgPins.Pin(res, func() { searchReleased++ })
		return res, nil
	}).Build()
	defer searchPatch.UnPatch()

	sStream, err := local.SearchSegmentsStream(ctx, &querypb.SearchRequest{
		Req: &internalpb.SearchRequest{Nq: 1, Topk: 2}, DmlChannels: []string{"a"},
	}, 1)
	require.NoError(t, err)
	defer sStream.Close()
	require.Equal(t, 1, searchReleased, "LocalWorker must unmarshal SlicedBlob and release MsgPins immediately")

	chunk, err := sStream.Recv()
	require.NoError(t, err)
	require.Empty(t, chunk.GetSlicedBlob())
	require.Equal(t, []int64{7, 8}, chunk.GetResultData().GetIds().GetIntId().GetData())
	_, err = sStream.Recv()
	require.ErrorIs(t, err, io.EOF)

	_, err = local.SearchSegmentsStream(ctx, &querypb.SearchRequest{
		Req: &internalpb.SearchRequest{Nq: 1, Topk: 2}, DmlChannels: []string{"a"},
	}, 0)
	require.Error(t, err)

	qResult := &internalpb.RetrieveResults{
		Status: merr.Success(),
		Ids:    &schemapb.IDs{IdField: &schemapb.IDs_IntId{IntId: &schemapb.LongArray{Data: []int64{10, 20}}}},
	}
	qPatch := mockey.Mock((*QueryNode).QuerySegments).To(func(_ *QueryNode, _ context.Context, _ *querypb.QueryRequest) (*internalpb.RetrieveResults, error) {
		return qResult, nil
	}).Build()
	defer qPatch.UnPatch()

	qStream, err := local.QuerySegmentsReduceStream(ctx, &querypb.QueryRequest{
		Req: &internalpb.RetrieveRequest{}, DmlChannels: []string{"a"},
	}, 1)
	require.NoError(t, err)
	defer qStream.Close()
	gotQ, err := qStream.Recv()
	require.NoError(t, err)
	require.Same(t, qResult, gotQ)
	_, err = qStream.Recv()
	require.ErrorIs(t, err, io.EOF)
}

func TestQueryReduceStreamWorkerClearsOnGRPCNotInMemory(t *testing.T) {
	newVarCharResult := func() *internalpb.RetrieveResults {
		return &internalpb.RetrieveResults{
			Status: merr.Success(),
			Ids:    &schemapb.IDs{IdField: &schemapb.IDs_StrId{StrId: &schemapb.StringArray{Data: []string{"a", "b"}}}},
			FieldsData: []*schemapb.FieldData{{
				FieldId: 101, Type: schemapb.DataType_VarChar,
				Field: &schemapb.FieldData_Scalars{Scalars: &schemapb.ScalarField{
					Data: &schemapb.ScalarField_StringData{StringData: &schemapb.StringArray{Data: []string{"val-a", "val-b"}}},
				}},
			}},
		}
	}

	var current *internalpb.RetrieveResults
	node := &QueryNode{}
	patch := mockey.Mock((*QueryNode).QuerySegments).To(func(_ *QueryNode, _ context.Context, _ *querypb.QueryRequest) (*internalpb.RetrieveResults, error) {
		current = newVarCharResult()
		return current, nil
	}).Build()
	defer patch.UnPatch()

	ctx, cancel := context.WithTimeout(context.Background(), 3*time.Second)
	defer cancel()

	// Real gRPC transport: sent worker sub-slices are cleared after Send marshals them.
	listener := bufconn.Listen(1 << 16)
	server := grpc.NewServer()
	querypb.RegisterQueryNodeServer(server, node)
	go server.Serve(listener)
	defer server.Stop()

	conn, err := grpc.NewClient("passthrough:///querynode-clear",
		grpc.WithTransportCredentials(insecure.NewCredentials()),
		grpc.WithContextDialer(func(ctx context.Context, _ string) (net.Conn, error) {
			return listener.DialContext(ctx)
		}))
	require.NoError(t, err)
	defer conn.Close()

	_, stream, err := queryutil.OpenQueryReduceStream(ctx, querypb.NewQueryNodeClient(conn), &querypb.QueryRequest{
		Req: &internalpb.RetrieveRequest{}, DmlChannels: []string{"a"},
	}, 1, true)
	require.NoError(t, err)
	var gotVals []string
	for {
		chunk, err := stream.Recv()
		if err == io.EOF {
			break
		}
		require.NoError(t, err)
		gotVals = append(gotVals, chunk.GetFieldsData()[0].GetScalars().GetStringData().GetData()...)
	}
	require.NoError(t, stream.Close())
	require.Equal(t, []string{"val-a", "val-b"}, gotVals)
	require.Equal(t, []string{"", ""}, current.GetFieldsData()[0].GetScalars().GetStringData().GetData())

	// In-memory wrapper (Standalone): must NOT clear sent sub-slices because Send delivers raw pointers.
	_, inMemStream, err := queryutil.OpenQueryReduceStream(ctx, wrappers.WrapQueryNodeServerAsClient(node), &querypb.QueryRequest{
		Req: &internalpb.RetrieveRequest{}, DmlChannels: []string{"a"},
	}, 1, true)
	require.NoError(t, err)
	var gotInMem []string
	for {
		chunk, err := inMemStream.Recv()
		if err == io.EOF {
			break
		}
		require.NoError(t, err)
		gotInMem = append(gotInMem, chunk.GetFieldsData()[0].GetScalars().GetStringData().GetData()...)
	}
	require.NoError(t, inMemStream.Close())
	require.Equal(t, []string{"val-a", "val-b"}, gotInMem)
	require.Equal(t, []string{"val-a", "val-b"}, current.GetFieldsData()[0].GetScalars().GetStringData().GetData())
}

func TestSearchStreamInMemoryDecodesPinnedBlobBeforeRelease(t *testing.T) {
	searchData := &schemapb.SearchResultData{
		NumQueries: 1, TopK: 2, Topks: []int64{2}, Scores: []float32{0.9, 0.5},
		Ids: &schemapb.IDs{IdField: &schemapb.IDs_IntId{IntId: &schemapb.LongArray{Data: []int64{7, 8}}}},
	}
	rawBlob, err := proto.Marshal(searchData)
	require.NoError(t, err)

	var released atomic.Int32
	node := &QueryNode{}
	patch := mockey.Mock((*QueryNode).SearchSegments).To(func(_ *QueryNode, _ context.Context, _ *querypb.SearchRequest) (*internalpb.SearchResults, error) {
		pinnedBlob := append([]byte(nil), rawBlob...)
		res := &internalpb.SearchResults{Status: merr.Success(), NumQueries: 1, TopK: 2, SlicedBlob: pinnedBlob, SlicedNumCount: 1}
		resource.MsgPins.Pin(res, func() {
			released.Add(1)
			// Simulate C++ freeing the native memory backing SlicedBlob.
			clear(pinnedBlob)
		})
		return res, nil
	}).Build()
	defer patch.UnPatch()

	ctx, cancel := context.WithTimeout(context.Background(), 3*time.Second)
	defer cancel()

	client := wrappers.WrapQueryNodeServerAsClient(node)
	stream, err := client.SearchSegmentsStream(ctx)
	require.NoError(t, err)
	require.NoError(t, stream.Send(&querypb.SearchStreamRequest{
		ChunkBytes: 256 * 1024,
		Request: &querypb.SearchRequest{
			Req: &internalpb.SearchRequest{Nq: 1, Topk: 2}, DmlChannels: []string{"a"},
		},
	}))
	require.NoError(t, stream.CloseSend())

	chunk, err := stream.Recv()
	require.NoError(t, err)
	require.Empty(t, chunk.GetSlicedBlob(), "InMemoryStreamer must decode SlicedBlob before releasing pin")
	require.Equal(t, []int64{7, 8}, chunk.GetResultData().GetIds().GetIntId().GetData())
	_, err = stream.Recv()
	require.ErrorIs(t, err, io.EOF)
	require.EqualValues(t, 1, released.Load())
}

type pullCountSearchStream struct {
	chunks []*internalpb.SearchResults
	idx    int
	pulls  *atomic.Int64
	closed *atomic.Bool
}

func (s *pullCountSearchStream) Recv() (*internalpb.SearchResults, error) {
	if s.idx >= len(s.chunks) {
		return nil, io.EOF
	}
	s.pulls.Add(1)
	c := s.chunks[s.idx]
	s.idx++
	return c, nil
}

func (s *pullCountSearchStream) Close() error {
	if s.closed != nil {
		s.closed.Store(true)
	}
	return nil
}

func (s *pullCountSearchStream) Interrupt() (*internalpb.SearchResults, error) {
	return nil, merr.ErrServiceUnimplemented
}

type legacyPushOnlySearchServer struct {
	querypb.UnimplementedQueryNodeServer
	chunks []*internalpb.SearchResults
}

func (s *legacyPushOnlySearchServer) SearchSegmentsStream(stream querypb.QueryNode_SearchSegmentsStreamServer) error {
	if _, err := stream.Recv(); err != nil {
		return err
	}
	// Simulates an older server that ignores search-stream-pull metadata and
	// pushes every chunk immediately without calling stream.Recv() again.
	for _, c := range s.chunks {
		if err := stream.Send(c); err != nil {
			return err
		}
	}
	return nil
}

func makeTinySearchChunk(pk int64, score float32) *internalpb.SearchResults {
	return &internalpb.SearchResults{
		Status: merr.Success(), NumQueries: 1, TopK: 5, MetricType: "IP",
		ResultData: &schemapb.SearchResultData{
			NumQueries: 1, TopK: 5, Topks: []int64{1}, Scores: []float32{score},
			Ids: &schemapb.IDs{IdField: &schemapb.IDs_IntId{IntId: &schemapb.LongArray{Data: []int64{pk}}}},
		},
	}
}

func TestSearchSegmentsStreamPullCredits(t *testing.T) {
	var pulls atomic.Int64
	var closed atomic.Bool
	node := &QueryNode{}
	patch := mockey.Mock((*QueryNode).openGroupBySearchSegmentsStream).To(
		func(_ *QueryNode, _ context.Context, _ *querypb.SearchRequest, _ int32) (searchreducestream.ReduceStream, bool, error) {
			chunks := []*internalpb.SearchResults{
				makeTinySearchChunk(1, 0.9),
				makeTinySearchChunk(2, 0.8),
				makeTinySearchChunk(3, 0.7),
				makeTinySearchChunk(4, 0.6),
				makeTinySearchChunk(5, 0.5),
			}
			return &pullCountSearchStream{chunks: chunks, pulls: &pulls, closed: &closed}, true, nil
		},
	).Build()
	defer patch.UnPatch()

	listener := bufconn.Listen(1 << 16)
	server := grpc.NewServer()
	querypb.RegisterQueryNodeServer(server, node)
	go server.Serve(listener)
	defer server.Stop()

	conn, err := grpc.NewClient("passthrough:///querynode-pull",
		grpc.WithTransportCredentials(insecure.NewCredentials()),
		grpc.WithContextDialer(func(ctx context.Context, _ string) (net.Conn, error) {
			return listener.DialContext(ctx)
		}))
	require.NoError(t, err)
	defer conn.Close()

	client := querypb.NewQueryNodeClient(conn)
	req := &querypb.SearchRequest{
		Req:         &internalpb.SearchRequest{Nq: 1, Topk: 5, GroupByFieldId: 101},
		DmlChannels: []string{"ch"}, Scope: querypb.DataScope_Historical, SegmentIDs: []int64{1},
	}

	t.Run("losing_worker_stops_after_one_pull", func(t *testing.T) {
		pulls.Store(0)
		closed.Store(false)
		ctx, cancel := context.WithTimeout(context.Background(), 3*time.Second)
		defer cancel()

		stream, err := searchreducestream.OpenWorkerSearchStream(searchreducestream.WithPullCredits(ctx), client, req, 1024)
		require.NoError(t, err)

		first, err := stream.Recv()
		require.NoError(t, err)
		require.Equal(t, []int64{1}, first.GetResultData().GetIds().GetIntId().GetData())

		// Even with 24-byte payloads (far below HTTP/2 window), the server must
		// remain paused after Chunk 1 without pulling Chunk 2.
		time.Sleep(30 * time.Millisecond)
		require.Equal(t, int64(1), pulls.Load())

		require.NoError(t, stream.Close())
		require.Eventually(t, closed.Load, time.Second, 5*time.Millisecond)
		require.Equal(t, int64(1), pulls.Load())
	})

	t.Run("winning_worker_pulls_on_demand_to_eof", func(t *testing.T) {
		pulls.Store(0)
		closed.Store(false)
		ctx, cancel := context.WithTimeout(context.Background(), 3*time.Second)
		defer cancel()

		stream, err := searchreducestream.OpenWorkerSearchStream(searchreducestream.WithPullCredits(ctx), client, req, 1024)
		require.NoError(t, err)
		defer stream.Close()

		for want := int64(1); want <= 5; want++ {
			chunk, err := stream.Recv()
			require.NoError(t, err)
			require.Equal(t, []int64{want}, chunk.GetResultData().GetIds().GetIntId().GetData())
			require.Equal(t, want, pulls.Load())
		}
		_, err = stream.Recv()
		require.ErrorIs(t, err, io.EOF)
		require.Equal(t, int64(5), pulls.Load())
	})

	t.Run("legacy_push_client_unchanged", func(t *testing.T) {
		pulls.Store(0)
		ctx, cancel := context.WithTimeout(context.Background(), 3*time.Second)
		defer cancel()

		stream, err := searchreducestream.OpenWorkerSearchStream(ctx, client, req, 1024)
		require.NoError(t, err)
		defer stream.Close()

		var got []int64
		for {
			chunk, err := stream.Recv()
			if errors.Is(err, io.EOF) {
				break
			}
			require.NoError(t, err)
			got = append(got, chunk.GetResultData().GetIds().GetIntId().GetData()...)
		}
		require.Equal(t, []int64{1, 2, 3, 4, 5}, got)
	})

	t.Run("new_pull_client_against_old_push_server", func(t *testing.T) {
		oldListener := bufconn.Listen(1 << 16)
		oldServer := grpc.NewServer()
		querypb.RegisterQueryNodeServer(oldServer, &legacyPushOnlySearchServer{
			chunks: []*internalpb.SearchResults{makeTinySearchChunk(10, 0.9), makeTinySearchChunk(20, 0.8)},
		})
		go oldServer.Serve(oldListener)
		defer oldServer.Stop()

		oldConn, err := grpc.NewClient("passthrough:///old-push-server",
			grpc.WithTransportCredentials(insecure.NewCredentials()),
			grpc.WithContextDialer(func(ctx context.Context, _ string) (net.Conn, error) {
				return oldListener.DialContext(ctx)
			}))
		require.NoError(t, err)
		defer oldConn.Close()

		ctx, cancel := context.WithTimeout(context.Background(), 3*time.Second)
		defer cancel()

		stream, err := searchreducestream.OpenWorkerSearchStream(searchreducestream.WithPullCredits(ctx), querypb.NewQueryNodeClient(oldConn), req, 1024)
		require.NoError(t, err)
		defer stream.Close()

		var got []int64
		for {
			chunk, err := stream.Recv()
			if errors.Is(err, io.EOF) {
				break
			}
			require.NoError(t, err)
			got = append(got, chunk.GetResultData().GetIds().GetIntId().GetData()...)
		}
		require.Equal(t, []int64{10, 20}, got)
	})
}
