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

#include <gtest/gtest.h>
#include <algorithm>
#include <cstdint>
#include <future>
#include <map>
#include <memory>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include "common/Consts.h"
#include "common/EasyAssert.h"
#include "common/Schema.h"
#include "common/Types.h"
#include "futures/future_c.h"
#include "knowhere/comp/index_param.h"
#include "pb/plan.pb.h"
#include "pb/schema.pb.h"
#include "query/Plan.h"
#include "segcore/ChunkedSegmentSealedImpl.h"
#include "segcore/SegmentGrowing.h"
#include "segcore/search_result_export_c.h"
#include "segcore/search_segment_iterator_c.h"
#include "test_utils/DataGen.h"
#include "test_utils/c_api_test_utils.h"
#include "test_utils/cachinglayer_test_utils.h"
#include "test_utils/storage_test_utils.h"

namespace milvus::segcore {
namespace {

CStatus
AwaitFuture(CFuture* future, void** out_ptr) {
    std::promise<void> ready;
    auto done = ready.get_future();
    future_register_ready_callback(
        future,
        [](CLockedGoMutex* state) {
            reinterpret_cast<std::promise<void>*>(state)->set_value();
        },
        reinterpret_cast<CLockedGoMutex*>(&ready));
    done.wait();
    CStatus status = future_leak_and_get(future, out_ptr);
    future_destroy(future);
    return status;
}

struct TestSegmentFixture {
    SchemaPtr schema;
    FieldId pk_fid;
    FieldId grp_int_fid;
    FieldId grp_str_fid;
    FieldId payload_fid;
    FieldId vec_fid;
    std::unique_ptr<SegmentSealed> segment;
};

TestSegmentFixture
BuildIndexedGroupBySegment(int64_t n,
                           int dim,
                           bool load_index = true,
                           bool nullable_group = false,
                           const std::string& metric = knowhere::metric::L2) {
    TestSegmentFixture fx;
    fx.schema = std::make_shared<Schema>();
    fx.pk_fid = fx.schema->AddDebugField("pk", DataType::INT64);
    fx.grp_int_fid =
        fx.schema->AddDebugField("grp_int", DataType::INT64, nullable_group);
    fx.grp_str_fid =
        fx.schema->AddDebugField("grp_str", DataType::VARCHAR, nullable_group);
    fx.payload_fid = fx.schema->AddDebugField("payload", DataType::INT64);
    fx.vec_fid =
        fx.schema->AddDebugField("vec", DataType::VECTOR_FLOAT, dim, metric);
    fx.schema->set_primary_field_id(fx.pk_fid);

    auto raw = DataGen(fx.schema, n, 42);
    for (auto& fd : *raw.raw_->mutable_fields_data()) {
        if (fd.field_id() == fx.pk_fid.get()) {
            auto* data = fd.mutable_scalars()->mutable_long_data();
            for (int64_t i = 0; i < n; ++i) {
                data->set_data(static_cast<int>(i), 1000 + i);
            }
        } else if (fd.field_id() == fx.grp_int_fid.get()) {
            auto* data = fd.mutable_scalars()->mutable_long_data();
            if (nullable_group) {
                fd.clear_valid_data();
                auto* valid = fd.mutable_scalars()->mutable_valid_data();
                valid->Clear();
                data->clear_data();
                for (int64_t i = 0; i < n; ++i) {
                    if (i % 7 == 0) {
                        valid->Add(false);
                        data->add_data(0);
                    } else {
                        valid->Add(true);
                        data->add_data(i % 20);
                    }
                }
                SyncFieldDataRowValidData(&fd);
            } else {
                for (int64_t i = 0; i < n; ++i) {
                    data->set_data(static_cast<int>(i), i % 20);
                }
            }
        } else if (fd.field_id() == fx.grp_str_fid.get()) {
            auto* data = fd.mutable_scalars()->mutable_string_data();
            if (nullable_group) {
                fd.clear_valid_data();
                auto* valid = fd.mutable_scalars()->mutable_valid_data();
                valid->Clear();
                data->clear_data();
                for (int64_t i = 0; i < n; ++i) {
                    if (i % 9 == 0) {
                        valid->Add(false);
                        data->add_data("");
                    } else {
                        valid->Add(true);
                        data->add_data("g_" + std::to_string(i % 15));
                    }
                }
                SyncFieldDataRowValidData(&fd);
            } else {
                for (int64_t i = 0; i < n; ++i) {
                    data->set_data(static_cast<int>(i),
                                   "g_" + std::to_string(i % 15));
                }
            }
        } else if (fd.field_id() == fx.payload_fid.get()) {
            auto* data = fd.mutable_scalars()->mutable_long_data();
            for (int64_t i = 0; i < n; ++i) {
                data->set_data(static_cast<int>(i), 5000 + i);
            }
        }
    }

    fx.segment = CreateSealedWithFieldDataLoaded(fx.schema, raw);
    if (load_index) {
        auto vec_data = raw.get_col<float>(fx.vec_fid);
        auto indexing = GenVecIndexing(
            n, dim, vec_data.data(), knowhere::IndexEnum::INDEX_HNSW);
        LoadIndexInfo load_index_info;
        load_index_info.field_id = fx.vec_fid.get();
        load_index_info.index_params = GenIndexParams(indexing.get());
        load_index_info.index_params["metric_type"] = metric;
        load_index_info.cache_index =
            CreateTestCacheIndex("test_groupby_iter", std::move(indexing));
        fx.segment->LoadIndex(load_index_info);
    }
    return fx;
}

std::unique_ptr<query::Plan>
BuildGroupByPlan(const SchemaPtr& schema,
                 const std::string& expr,
                 int64_t topk,
                 const std::string& metric,
                 const std::string& search_params,
                 const std::vector<FieldId>& group_by_fids,
                 int64_t group_size,
                 bool strict_group_size = false,
                 const std::vector<FieldId>& output_fids = {}) {
    ScopedSchemaHandle handle(*schema);
    auto plan_str = handle.ParseGroupBySearch(expr,
                                              "vec",
                                              topk,
                                              metric,
                                              search_params,
                                              group_by_fids[0].get(),
                                              group_size,
                                              "",
                                              proto::schema::DataType::None,
                                              strict_group_size);
    proto::plan::PlanNode plan_proto;
    EXPECT_TRUE(plan_proto.ParseFromArray(plan_str.data(),
                                          static_cast<int>(plan_str.size())));
    auto* qi = plan_proto.mutable_vector_anns()->mutable_query_info();
    if (group_by_fids.size() > 1) {
        qi->clear_group_by_field_ids();
        for (auto fid : group_by_fids) {
            qi->add_group_by_field_ids(fid.get());
        }
    }
    for (auto fid : output_fids) {
        plan_proto.add_output_field_ids(fid.get());
    }
    auto serialized = plan_proto.SerializeAsString();
    return query::CreateSearchPlanByExpr(
        schema, serialized.data(), serialized.size());
}

struct CollectedHit {
    int64_t pk;
    float score;
    bool has_int_group{false};
    int64_t int_group{0};
    bool has_str_group{false};
    std::string str_group;
    bool has_payload{false};
    int64_t payload{0};
};

std::vector<std::vector<CollectedHit>>
DrainIterator(CSearchSegmentIterator iter,
              int64_t nq,
              int64_t* out_chunks = nullptr,
              int64_t* out_pulled = nullptr,
              int64_t min_query_index = 0,
              bool* out_phase1_truncated = nullptr) {
    std::vector<std::vector<CollectedHit>> per_q(static_cast<size_t>(nq));
    CTraceContext trace{nullptr, nullptr, 0};
    int64_t chunks = 0;
    int64_t pulled = 0;
    bool truncated = false;
    while (true) {
        void* raw_chunk = nullptr;
        auto status = AwaitFuture(
            AsyncNextSearchSegmentIterator(trace, iter, min_query_index),
            &raw_chunk);
        EXPECT_EQ(status.error_code, Success)
            << (status.error_msg ? status.error_msg : "");
        auto* chunk = static_cast<CSearchSegmentIteratorChunk*>(raw_chunk);
        EXPECT_NE(chunk, nullptr);
        pulled += chunk->pulled_count;
        if (chunk->phase1_truncated) {
            truncated = true;
        }
        if (chunk->eof) {
            DeleteSearchSegmentIteratorChunk(chunk);
            break;
        }
        ++chunks;
        proto::schema::SearchResultData data;
        EXPECT_TRUE(
            data.ParseFromArray(chunk->proto.proto_blob,
                                static_cast<int>(chunk->proto.proto_size)));
        EXPECT_EQ(data.num_queries(), nq);
        EXPECT_EQ(data.topks_size(), nq);
        int64_t row = 0;
        for (int64_t q = 0; q < nq; ++q) {
            const int64_t cnt = data.topks(static_cast<int>(q));
            for (int64_t j = 0; j < cnt; ++j, ++row) {
                CollectedHit hit;
                hit.pk = data.ids().int_id().data(static_cast<int>(row));
                hit.score = data.scores(static_cast<int>(row));
                for (const auto& gbv : data.group_by_field_values()) {
                    const bool valid = gbv.valid_data_size() == 0 ||
                                       gbv.valid_data(static_cast<int>(row));
                    if (gbv.type() == proto::schema::DataType::Int64) {
                        hit.has_int_group = valid;
                        if (valid) {
                            hit.int_group = gbv.scalars().long_data().data(
                                static_cast<int>(row));
                        }
                    } else if (gbv.type() == proto::schema::DataType::VarChar) {
                        hit.has_str_group = valid;
                        if (valid) {
                            hit.str_group = gbv.scalars().string_data().data(
                                static_cast<int>(row));
                        }
                    }
                }
                if (data.fields_data_size() > 0) {
                    const auto& pf = data.fields_data(0);
                    hit.has_payload = true;
                    hit.payload =
                        pf.scalars().long_data().data(static_cast<int>(row));
                }
                per_q[static_cast<size_t>(q)].push_back(std::move(hit));
            }
        }
        DeleteSearchSegmentIteratorChunk(chunk);
    }
    if (out_chunks != nullptr) {
        *out_chunks = chunks;
    }
    if (out_pulled != nullptr) {
        *out_pulled = pulled;
    }
    if (out_phase1_truncated != nullptr) {
        *out_phase1_truncated = truncated;
    }
    return per_q;
}

TEST(GroupBySegmentIteratorTest, GroupSize1MatchesBatch) {
    constexpr int64_t N = 200;
    constexpr int DIM = 16;
    constexpr int64_t TOPK = 10;
    auto fx = BuildIndexedGroupBySegment(N, DIM);
    auto plan = BuildGroupByPlan(fx.schema,
                                 "",
                                 TOPK,
                                 knowhere::metric::L2,
                                 "{\"ef\": 64}",
                                 {fx.grp_int_fid},
                                 /*group_size=*/1,
                                 /*strict_group_size=*/false,
                                 {fx.payload_fid});
    auto phg_raw = CreatePlaceholderGroup(1, DIM, 77);
    auto phg = ParsePlaceholderGroup(plan.get(), phg_raw.SerializeAsString());

    auto batch = fx.segment->Search(plan.get(), phg.get(), MAX_TIMESTAMP);
    fx.segment->FillPrimaryKeys(plan.get(), *batch);
    ASSERT_TRUE(batch->composite_group_by_values_.has_value());
    ASSERT_EQ(batch->seg_offsets_.size(), static_cast<size_t>(TOPK));

    CTraceContext trace{nullptr, nullptr, 0};
    void* raw_iter = nullptr;
    auto open_status =
        AwaitFuture(AsyncOpenGroupBySegmentIterator(trace,
                                                    fx.segment.get(),
                                                    plan.get(),
                                                    phg.get(),
                                                    MAX_TIMESTAMP,
                                                    0,
                                                    0,
                                                    0,
                                                    false,
                                                    TOPK,
                                                    /*batch_size=*/3),
                    &raw_iter);
    ASSERT_EQ(open_status.error_code, Success);
    auto iter = static_cast<CSearchSegmentIterator>(raw_iter);

    int64_t chunks = 0;
    int64_t pulled = 0;
    auto per_q = DrainIterator(iter, 1, &chunks, &pulled);
    DeleteSearchSegmentIterator(iter);

    EXPECT_GT(chunks, 1);
    EXPECT_GT(pulled, 0);
    ASSERT_EQ(per_q[0].size(), batch->seg_offsets_.size());

    std::set<int64_t> batch_pks;
    std::set<int64_t> iter_pks;
    std::set<int64_t> iter_groups;
    for (size_t i = 0; i < batch->primary_keys_.size(); ++i) {
        batch_pks.insert(std::get<int64_t>(batch->primary_keys_[i]));
    }
    for (const auto& h : per_q[0]) {
        iter_pks.insert(h.pk);
        ASSERT_TRUE(h.has_int_group);
        iter_groups.insert(h.int_group);
        ASSERT_TRUE(h.has_payload);
        EXPECT_EQ(h.payload, h.pk + 4000);
    }
    EXPECT_EQ(iter_pks, batch_pks);
    EXPECT_EQ(iter_groups.size(), static_cast<size_t>(TOPK));
}

TEST(GroupBySegmentIteratorTest, GroupSize3NonStrictMatchesBatchAndEarlyClose) {
    constexpr int64_t N = 200;
    constexpr int DIM = 16;
    constexpr int64_t TOPK = 8;
    constexpr int64_t GROUP_SIZE = 3;
    auto fx = BuildIndexedGroupBySegment(N, DIM);
    auto plan = BuildGroupByPlan(fx.schema,
                                 "",
                                 TOPK,
                                 knowhere::metric::L2,
                                 "{\"ef\": 64}",
                                 {fx.grp_int_fid},
                                 GROUP_SIZE,
                                 /*strict_group_size=*/false);
    auto phg_raw = CreatePlaceholderGroup(1, DIM, 88);
    auto phg = ParsePlaceholderGroup(plan.get(), phg_raw.SerializeAsString());

    auto batch = fx.segment->Search(plan.get(), phg.get(), MAX_TIMESTAMP);
    fx.segment->FillPrimaryKeys(plan.get(), *batch);

    CTraceContext trace{nullptr, nullptr, 0};
    void* raw_iter = nullptr;
    ASSERT_EQ(AwaitFuture(AsyncOpenGroupBySegmentIterator(trace,
                                                          fx.segment.get(),
                                                          plan.get(),
                                                          phg.get(),
                                                          MAX_TIMESTAMP,
                                                          0,
                                                          0,
                                                          0,
                                                          false,
                                                          TOPK,
                                                          /*batch_size=*/4),
                          &raw_iter)
                  .error_code,
              Success);
    auto iter = static_cast<CSearchSegmentIterator>(raw_iter);

    int64_t full_pulled = 0;
    auto per_q = DrainIterator(iter, 1, nullptr, &full_pulled);
    DeleteSearchSegmentIterator(iter);

    std::set<int64_t> batch_pks;
    std::set<int64_t> iter_pks;
    std::map<int64_t, int> group_counts;
    for (const auto& pk : batch->primary_keys_) {
        batch_pks.insert(std::get<int64_t>(pk));
    }
    for (const auto& h : per_q[0]) {
        iter_pks.insert(h.pk);
        ASSERT_TRUE(h.has_int_group);
        group_counts[h.int_group]++;
    }
    EXPECT_EQ(iter_pks, batch_pks);
    EXPECT_EQ(group_counts.size(), static_cast<size_t>(TOPK));
    for (const auto& [g, cnt] : group_counts) {
        EXPECT_LE(cnt, GROUP_SIZE);
    }

    // Verify closing after 1 small pull consumes strictly fewer iterator steps.
    raw_iter = nullptr;
    ASSERT_EQ(AwaitFuture(AsyncOpenGroupBySegmentIterator(trace,
                                                          fx.segment.get(),
                                                          plan.get(),
                                                          phg.get(),
                                                          MAX_TIMESTAMP,
                                                          0,
                                                          0,
                                                          0,
                                                          false,
                                                          TOPK,
                                                          /*batch_size=*/2),
                          &raw_iter)
                  .error_code,
              Success);
    iter = static_cast<CSearchSegmentIterator>(raw_iter);
    void* raw_chunk = nullptr;
    ASSERT_EQ(
        AwaitFuture(AsyncNextSearchSegmentIterator(trace, iter, 0), &raw_chunk)
            .error_code,
        Success);
    auto* first_chunk = static_cast<CSearchSegmentIteratorChunk*>(raw_chunk);
    EXPECT_FALSE(first_chunk->eof);
    EXPECT_LT(first_chunk->pulled_count, full_pulled);
    DeleteSearchSegmentIteratorChunk(first_chunk);
    DeleteSearchSegmentIterator(iter);
}

TEST(GroupBySegmentIteratorTest, MultiFieldNullableGroupBy) {
    constexpr int64_t N = 160;
    constexpr int DIM = 16;
    constexpr int64_t TOPK = 10;
    auto fx = BuildIndexedGroupBySegment(
        N, DIM, /*load_index=*/true, /*nullable_group=*/true);
    auto plan = BuildGroupByPlan(fx.schema,
                                 "",
                                 TOPK,
                                 knowhere::metric::L2,
                                 "{\"ef\": 64}",
                                 {fx.grp_int_fid, fx.grp_str_fid},
                                 /*group_size=*/2,
                                 /*strict_group_size=*/false);
    auto phg_raw = CreatePlaceholderGroup(1, DIM, 99);
    auto phg = ParsePlaceholderGroup(plan.get(), phg_raw.SerializeAsString());

    auto batch = fx.segment->Search(plan.get(), phg.get(), MAX_TIMESTAMP);
    fx.segment->FillPrimaryKeys(plan.get(), *batch);

    CTraceContext trace{nullptr, nullptr, 0};
    void* raw_iter = nullptr;
    ASSERT_EQ(AwaitFuture(AsyncOpenGroupBySegmentIterator(trace,
                                                          fx.segment.get(),
                                                          plan.get(),
                                                          phg.get(),
                                                          MAX_TIMESTAMP,
                                                          0,
                                                          0,
                                                          0,
                                                          false,
                                                          TOPK,
                                                          /*batch_size=*/5),
                          &raw_iter)
                  .error_code,
              Success);
    auto iter = static_cast<CSearchSegmentIterator>(raw_iter);
    auto per_q = DrainIterator(iter, 1);
    DeleteSearchSegmentIterator(iter);

    std::set<int64_t> batch_pks;
    std::set<int64_t> iter_pks;
    for (const auto& pk : batch->primary_keys_) {
        batch_pks.insert(std::get<int64_t>(pk));
    }
    for (const auto& h : per_q[0]) {
        iter_pks.insert(h.pk);
    }
    EXPECT_EQ(iter_pks, batch_pks);
}

TEST(GroupBySegmentIteratorTest, MultiQueryAndSkipToQuery) {
    constexpr int64_t N = 200;
    constexpr int DIM = 16;
    constexpr int64_t TOPK = 6;
    constexpr int64_t NQ = 3;
    auto fx = BuildIndexedGroupBySegment(N, DIM);
    auto plan = BuildGroupByPlan(fx.schema,
                                 "",
                                 TOPK,
                                 knowhere::metric::L2,
                                 "{\"ef\": 64}",
                                 {fx.grp_int_fid},
                                 /*group_size=*/1);
    auto phg_raw = CreatePlaceholderGroup(NQ, DIM, 123);
    auto phg = ParsePlaceholderGroup(plan.get(), phg_raw.SerializeAsString());

    CTraceContext trace{nullptr, nullptr, 0};
    void* raw_iter = nullptr;
    ASSERT_EQ(AwaitFuture(AsyncOpenGroupBySegmentIterator(trace,
                                                          fx.segment.get(),
                                                          plan.get(),
                                                          phg.get(),
                                                          MAX_TIMESTAMP,
                                                          0,
                                                          0,
                                                          0,
                                                          false,
                                                          TOPK,
                                                          /*batch_size=*/2),
                          &raw_iter)
                  .error_code,
              Success);
    auto iter = static_cast<CSearchSegmentIterator>(raw_iter);

    // Pull one batch of q=0, then skip directly to q=2.
    void* raw_chunk = nullptr;
    ASSERT_EQ(
        AwaitFuture(AsyncNextSearchSegmentIterator(trace, iter, 0), &raw_chunk)
            .error_code,
        Success);
    auto* chunk0 = static_cast<CSearchSegmentIteratorChunk*>(raw_chunk);
    ASSERT_FALSE(chunk0->eof);
    proto::schema::SearchResultData data0;
    ASSERT_TRUE(data0.ParseFromArray(
        chunk0->proto.proto_blob, static_cast<int>(chunk0->proto.proto_size)));
    EXPECT_EQ(data0.topks(0), 2);
    EXPECT_EQ(data0.topks(1), 0);
    EXPECT_EQ(data0.topks(2), 0);
    DeleteSearchSegmentIteratorChunk(chunk0);

    auto rest =
        DrainIterator(iter, NQ, nullptr, nullptr, /*min_query_index=*/2);
    DeleteSearchSegmentIterator(iter);
    EXPECT_TRUE(rest[0].empty());
    EXPECT_TRUE(rest[1].empty());
    EXPECT_EQ(rest[2].size(), static_cast<size_t>(TOPK));
}

TEST(GroupBySegmentIteratorTest, PreFilterEmptyResultEmitsMetadataThenEOF) {
    constexpr int64_t N = 100;
    constexpr int DIM = 16;
    constexpr int64_t TOPK = 5;
    auto fx = BuildIndexedGroupBySegment(N, DIM);
    auto plan = BuildGroupByPlan(fx.schema,
                                 "payload < 0",
                                 TOPK,
                                 knowhere::metric::L2,
                                 "{\"ef\": 32}",
                                 {fx.grp_int_fid},
                                 /*group_size=*/1,
                                 /*strict_group_size=*/false,
                                 {fx.payload_fid});
    auto phg_raw = CreatePlaceholderGroup(1, DIM, 55);
    auto phg = ParsePlaceholderGroup(plan.get(), phg_raw.SerializeAsString());

    CTraceContext trace{nullptr, nullptr, 0};
    void* raw_iter = nullptr;
    ASSERT_EQ(AwaitFuture(AsyncOpenGroupBySegmentIterator(trace,
                                                          fx.segment.get(),
                                                          plan.get(),
                                                          phg.get(),
                                                          MAX_TIMESTAMP,
                                                          0,
                                                          0,
                                                          0,
                                                          false,
                                                          TOPK,
                                                          /*batch_size=*/2),
                          &raw_iter)
                  .error_code,
              Success);
    auto iter = static_cast<CSearchSegmentIterator>(raw_iter);

    int64_t chunks = 0;
    auto per_q = DrainIterator(iter, 1, &chunks);
    DeleteSearchSegmentIterator(iter);
    EXPECT_EQ(chunks, 1);
    EXPECT_TRUE(per_q[0].empty());
}

TEST(GroupBySegmentIteratorTest, RejectsIneligibleShapesWithUnsupported) {
    constexpr int64_t N = 80;
    constexpr int DIM = 16;
    auto fx = BuildIndexedGroupBySegment(N, DIM);
    auto phg_raw = CreatePlaceholderGroup(1, DIM, 66);
    CTraceContext trace{nullptr, nullptr, 0};

    // 1. strict_group_size = true -> Unsupported.
    {
        auto plan = BuildGroupByPlan(fx.schema,
                                     "",
                                     5,
                                     knowhere::metric::L2,
                                     "{\"ef\": 32}",
                                     {fx.grp_int_fid},
                                     /*group_size=*/2,
                                     /*strict_group_size=*/true);
        auto phg =
            ParsePlaceholderGroup(plan.get(), phg_raw.SerializeAsString());
        void* raw_iter = nullptr;
        auto status =
            AwaitFuture(AsyncOpenGroupBySegmentIterator(trace,
                                                        fx.segment.get(),
                                                        plan.get(),
                                                        phg.get(),
                                                        MAX_TIMESTAMP,
                                                        0,
                                                        0,
                                                        0,
                                                        false,
                                                        5,
                                                        2),
                        &raw_iter);
        EXPECT_EQ(status.error_code, Unsupported);
        EXPECT_EQ(raw_iter, nullptr);
    }

    // 1b. strict_group_size = true with group_size = 1 -> Supported (identical to non-strict g=1).
    {
        auto plan = BuildGroupByPlan(fx.schema,
                                     "",
                                     5,
                                     knowhere::metric::L2,
                                     "{\"ef\": 32}",
                                     {fx.grp_int_fid},
                                     /*group_size=*/1,
                                     /*strict_group_size=*/true);
        auto phg =
            ParsePlaceholderGroup(plan.get(), phg_raw.SerializeAsString());
        void* raw_iter = nullptr;
        auto status =
            AwaitFuture(AsyncOpenGroupBySegmentIterator(trace,
                                                        fx.segment.get(),
                                                        plan.get(),
                                                        phg.get(),
                                                        MAX_TIMESTAMP,
                                                        0,
                                                        0,
                                                        0,
                                                        false,
                                                        5,
                                                        2),
                        &raw_iter);
        ASSERT_EQ(status.error_code, Success);
        ASSERT_NE(raw_iter, nullptr);
        DeleteSearchSegmentIterator(raw_iter);
    }

    // 2. Non-group-by plain ANN -> Unsupported.
    {
        ScopedSchemaHandle handle(*fx.schema);
        auto plan_str = handle.ParseSearch(
            "", "vec", 5, knowhere::metric::L2, "{\"ef\": 32}");
        auto plan = query::CreateSearchPlanByExpr(
            fx.schema, plan_str.data(), plan_str.size());
        auto phg =
            ParsePlaceholderGroup(plan.get(), phg_raw.SerializeAsString());
        void* raw_iter = nullptr;
        auto status =
            AwaitFuture(AsyncOpenGroupBySegmentIterator(trace,
                                                        fx.segment.get(),
                                                        plan.get(),
                                                        phg.get(),
                                                        MAX_TIMESTAMP,
                                                        0,
                                                        0,
                                                        0,
                                                        false,
                                                        5,
                                                        2),
                        &raw_iter);
        EXPECT_EQ(status.error_code, Unsupported);
        EXPECT_EQ(raw_iter, nullptr);
    }

    // 3. Unindexed sealed segment -> Unsupported.
    {
        auto unindexed =
            BuildIndexedGroupBySegment(N, DIM, /*load_index=*/false);
        auto plan = BuildGroupByPlan(unindexed.schema,
                                     "",
                                     5,
                                     knowhere::metric::L2,
                                     "{\"ef\": 32}",
                                     {unindexed.grp_int_fid},
                                     /*group_size=*/1);
        auto phg =
            ParsePlaceholderGroup(plan.get(), phg_raw.SerializeAsString());
        void* raw_iter = nullptr;
        auto status =
            AwaitFuture(AsyncOpenGroupBySegmentIterator(trace,
                                                        unindexed.segment.get(),
                                                        plan.get(),
                                                        phg.get(),
                                                        MAX_TIMESTAMP,
                                                        0,
                                                        0,
                                                        0,
                                                        false,
                                                        5,
                                                        2),
                        &raw_iter);
        EXPECT_EQ(status.error_code, Unsupported);
        EXPECT_EQ(raw_iter, nullptr);
    }
}

TEST(GroupBySegmentIteratorTest, StrictPhase1OnlyAndCandidateBudgetTruncation) {
    constexpr int64_t N = 200;
    constexpr int DIM = 16;
    auto fx = BuildIndexedGroupBySegment(N, DIM);
    auto phg_raw = CreatePlaceholderGroup(1, DIM, 91);
    CTraceContext trace{nullptr, nullptr, 0};

    // Without truncation: strict_group_phase1_only stops at topK distinct
    // groups (does not run Phase 2 per-group fill) and matches Batch phase1.
    {
        constexpr int64_t TOPK = 6;
        constexpr int64_t GROUP_SIZE = 4;
        auto plan = BuildGroupByPlan(
            fx.schema,
            "",
            TOPK,
            knowhere::metric::L2,
            "{\"ef\": 64, \"strict_group_strategy\": \"per_group\", "
            "\"strict_group_phase1_only\": true}",
            {fx.grp_int_fid},
            GROUP_SIZE,
            /*strict_group_size=*/true);
        auto phg =
            ParsePlaceholderGroup(plan.get(), phg_raw.SerializeAsString());

        auto batch = fx.segment->Search(plan.get(), phg.get(), MAX_TIMESTAMP);
        fx.segment->FillPrimaryKeys(plan.get(), *batch);
        EXPECT_FALSE(GetSearchResultStrictGroupPhase1Truncated(batch.get()));

        void* raw_iter = nullptr;
        auto open_status =
            AwaitFuture(AsyncOpenGroupBySegmentIterator(trace,
                                                        fx.segment.get(),
                                                        plan.get(),
                                                        phg.get(),
                                                        MAX_TIMESTAMP,
                                                        0,
                                                        0,
                                                        0,
                                                        false,
                                                        TOPK,
                                                        /*batch_size=*/3),
                        &raw_iter);
        ASSERT_EQ(open_status.error_code, Success)
            << (open_status.error_msg ? open_status.error_msg : "");
        auto iter = static_cast<CSearchSegmentIterator>(raw_iter);

        bool truncated = false;
        auto per_q = DrainIterator(iter, 1, nullptr, nullptr, 0, &truncated);
        DeleteSearchSegmentIterator(iter);
        EXPECT_FALSE(truncated);

        std::set<int64_t> batch_pks;
        for (const auto& pk : batch->primary_keys_) {
            batch_pks.insert(std::get<int64_t>(pk));
        }
        std::set<int64_t> iter_pks;
        for (const auto& h : per_q[0]) {
            iter_pks.insert(h.pk);
        }
        EXPECT_EQ(iter_pks, batch_pks);
    }

    // With candidate budget exhaustion: segment has 20 distinct groups,
    // request topK=25, group_size=2, weight=1 -> budget = 50 < N.
    // Both Batch and GroupBySegmentIterator must report phase1_truncated.
    {
        constexpr int64_t TOPK = 25;
        constexpr int64_t GROUP_SIZE = 2;
        auto plan = BuildGroupByPlan(
            fx.schema,
            "",
            TOPK,
            knowhere::metric::L2,
            "{\"ef\": 128, \"strict_group_strategy\": \"per_group\", "
            "\"strict_group_phase1_only\": true, "
            "\"strict_group_phase1_candidate_weight\": 1}",
            {fx.grp_int_fid},
            GROUP_SIZE,
            /*strict_group_size=*/true);
        auto phg =
            ParsePlaceholderGroup(plan.get(), phg_raw.SerializeAsString());

        auto batch = fx.segment->Search(plan.get(), phg.get(), MAX_TIMESTAMP);
        EXPECT_TRUE(GetSearchResultStrictGroupPhase1Truncated(batch.get()));

        void* raw_iter = nullptr;
        auto open_status =
            AwaitFuture(AsyncOpenGroupBySegmentIterator(trace,
                                                        fx.segment.get(),
                                                        plan.get(),
                                                        phg.get(),
                                                        MAX_TIMESTAMP,
                                                        0,
                                                        0,
                                                        0,
                                                        false,
                                                        TOPK,
                                                        /*batch_size=*/4),
                        &raw_iter);
        ASSERT_EQ(open_status.error_code, Success);
        auto iter = static_cast<CSearchSegmentIterator>(raw_iter);

        int64_t pulled = 0;
        bool truncated = false;
        auto per_q = DrainIterator(iter, 1, nullptr, &pulled, 0, &truncated);
        DeleteSearchSegmentIterator(iter);
        EXPECT_TRUE(truncated);
        EXPECT_EQ(pulled, 50);
        EXPECT_FALSE(per_q[0].empty());
    }
}

TEST(GroupBySegmentIteratorTest,
     StrictGroupBackfillSealedIndexedUnindexedAndNullable) {
    constexpr int64_t N = 200;
    constexpr int DIM = 16;
    auto phg_raw = CreatePlaceholderGroup(1, DIM, 123);

    // 1. Sealed indexed segment: backfill 3 target int64 groups + 1 absent key
    //    (9999 -> available==0 skip), with pre-filter payload >= 5020.
    {
        auto fx = BuildIndexedGroupBySegment(N, DIM, /*load_index=*/true);
        auto plan = BuildGroupByPlan(
            fx.schema,
            "payload >= 5020",
            /*topk=*/4,
            knowhere::metric::L2,
            "{\"ef\": 64, \"strict_group_strategy\": \"per_group\", "
            "\"strict_group_backfill\": {\"per_group_topk\": 3, "
            "\"keys\": [1, 5, 9, 9999]}}",
            {fx.grp_int_fid},
            /*group_size=*/3,
            /*strict_group_size=*/true);
        auto phg =
            ParsePlaceholderGroup(plan.get(), phg_raw.SerializeAsString());
        auto res = fx.segment->Search(plan.get(), phg.get(), MAX_TIMESTAMP);
        fx.segment->FillPrimaryKeys(plan.get(), *res);

        ASSERT_TRUE(res->composite_group_by_values_.has_value());
        ASSERT_EQ(res->group_size_.value_or(0), 3);
        ASSERT_EQ(res->topk_per_nq_prefix_sum_.size(), 2u);
        EXPECT_EQ(res->topk_per_nq_prefix_sum_[1], res->seg_offsets_.size());

        std::map<int64_t, int> counts;
        for (size_t i = 0; i < res->seg_offsets_.size(); ++i) {
            const auto pk = std::get<int64_t>(res->primary_keys_[i]);
            const auto row = pk - 1000;
            EXPECT_GE(row, 20);  // respects pre-filter payload >= 5020
            const auto& gkey = res->composite_group_by_values_.value()[i][0];
            ASSERT_TRUE(gkey.has_value());
            const auto gval = std::get<int64_t>(gkey.value());
            EXPECT_EQ(gval, row % 20);
            counts[gval]++;
        }
        EXPECT_EQ(counts.size(), 3u);
        EXPECT_EQ(counts[1], 3);
        EXPECT_EQ(counts[5], 3);
        EXPECT_EQ(counts[9], 3);
        EXPECT_EQ(counts.count(9999), 0u);
    }

    // 2. Sealed unindexed segment + nullable VARCHAR including JSON null key.
    {
        auto fx = BuildIndexedGroupBySegment(
            N, DIM, /*load_index=*/false, /*nullable_group=*/true);
        auto plan = BuildGroupByPlan(
            fx.schema,
            "",
            /*topk=*/3,
            knowhere::metric::L2,
            "{\"strict_group_strategy\": \"per_group\", "
            "\"strict_group_backfill\": {\"per_group_topk\": 2, "
            "\"keys\": [null, \"g_1\", \"missing_key\"]}}",
            {fx.grp_str_fid},
            /*group_size=*/2,
            /*strict_group_size=*/true);
        auto phg =
            ParsePlaceholderGroup(plan.get(), phg_raw.SerializeAsString());
        auto res = fx.segment->Search(plan.get(), phg.get(), MAX_TIMESTAMP);
        fx.segment->FillPrimaryKeys(plan.get(), *res);

        ASSERT_TRUE(res->composite_group_by_values_.has_value());
        int null_cnt = 0;
        int g1_cnt = 0;
        for (size_t i = 0; i < res->seg_offsets_.size(); ++i) {
            const auto& gkey = res->composite_group_by_values_.value()[i][0];
            if (!gkey.has_value() ||
                std::holds_alternative<std::monostate>(gkey.value())) {
                null_cnt++;
            } else {
                EXPECT_EQ(std::get<std::string>(gkey.value()), "g_1");
                g1_cnt++;
            }
        }
        EXPECT_EQ(null_cnt, 2);
        EXPECT_EQ(g1_cnt, 2);
    }

    // 3. Empty pre-filter (view.all() == true) returns 0 hits cleanly.
    {
        auto fx = BuildIndexedGroupBySegment(N, DIM, /*load_index=*/true);
        auto plan = BuildGroupByPlan(
            fx.schema,
            "payload < 0",
            /*topk=*/2,
            knowhere::metric::L2,
            "{\"ef\": 64, \"strict_group_strategy\": \"per_group\", "
            "\"strict_group_backfill\": {\"per_group_topk\": 3, "
            "\"keys\": [1, 2]}}",
            {fx.grp_int_fid},
            /*group_size=*/3,
            /*strict_group_size=*/true);
        auto phg =
            ParsePlaceholderGroup(plan.get(), phg_raw.SerializeAsString());
        auto res = fx.segment->Search(plan.get(), phg.get(), MAX_TIMESTAMP);
        ASSERT_TRUE(res->composite_group_by_values_.has_value());
        EXPECT_TRUE(res->seg_offsets_.empty());
        EXPECT_EQ(res->group_size_.value_or(0), 3);
    }
}

TEST(GroupBySegmentIteratorTest, StrictGroupBackfillGrowingSegment) {
    constexpr int64_t N = 120;
    constexpr int DIM = 16;
    auto schema = std::make_shared<Schema>();
    auto pk_fid = schema->AddDebugField("pk", DataType::INT64);
    auto grp_fid = schema->AddDebugField("grp_int", DataType::INT64);
    auto vec_fid = schema->AddDebugField(
        "vec", DataType::VECTOR_FLOAT, DIM, knowhere::metric::L2);
    schema->set_primary_field_id(pk_fid);

    auto raw = DataGen(schema, N, 55);
    for (auto& fd : *raw.raw_->mutable_fields_data()) {
        if (fd.field_id() == pk_fid.get()) {
            auto* data = fd.mutable_scalars()->mutable_long_data();
            for (int64_t i = 0; i < N; ++i) {
                data->set_data(static_cast<int>(i), 2000 + i);
            }
        } else if (fd.field_id() == grp_fid.get()) {
            auto* data = fd.mutable_scalars()->mutable_long_data();
            for (int64_t i = 0; i < N; ++i) {
                data->set_data(static_cast<int>(i), i % 10);
            }
        }
    }

    auto growing = CreateGrowingSegment(schema, empty_index_meta);
    growing->PreInsert(N);
    growing->Insert(
        0, N, raw.row_ids_.data(), raw.timestamps_.data(), raw.raw_);

    auto phg_raw = CreatePlaceholderGroup(1, DIM, 77);
    auto plan =
        BuildGroupByPlan(schema,
                         "",
                         /*topk=*/3,
                         knowhere::metric::L2,
                         "{\"strict_group_strategy\": \"per_group\", "
                         "\"strict_group_backfill\": {\"per_group_topk\": 3, "
                         "\"keys\": [2, 7, 99]}}",
                         {grp_fid},
                         /*group_size=*/3,
                         /*strict_group_size=*/true);
    auto phg = ParsePlaceholderGroup(plan.get(), phg_raw.SerializeAsString());
    auto res = growing->Search(plan.get(), phg.get(), MAX_TIMESTAMP);
    growing->FillPrimaryKeys(plan.get(), *res);

    ASSERT_TRUE(res->composite_group_by_values_.has_value());
    std::map<int64_t, int> counts;
    for (size_t i = 0; i < res->seg_offsets_.size(); ++i) {
        const auto pk = std::get<int64_t>(res->primary_keys_[i]);
        const auto row = pk - 2000;
        const auto& gkey = res->composite_group_by_values_.value()[i][0];
        ASSERT_TRUE(gkey.has_value());
        const auto gval = std::get<int64_t>(gkey.value());
        EXPECT_EQ(gval, row % 10);
        counts[gval]++;
    }
    EXPECT_EQ(counts.size(), 2u);
    EXPECT_EQ(counts[2], 3);
    EXPECT_EQ(counts[7], 3);
    EXPECT_EQ(counts.count(99), 0u);
}

}  // namespace
}  // namespace milvus::segcore
