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

#include "segcore/search_segment_iterator_c.h"

#include <folly/CancellationToken.h>
#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include "bitset/bitset.h"
#include "common/BitsetView.h"
#include "common/Consts.h"
#include "common/EasyAssert.h"
#include "common/FieldDataInterface.h"
#include "common/OpContext.h"
#include "common/QueryInfo.h"
#include "common/QueryResult.h"
#include "common/Tracer.h"
#include "common/Types.h"
#include "common/Utils.h"
#include "common/Vector.h"
#include "common/protobuf_utils.h"
#include "exec/QueryContext.h"
#include "exec/expression/Utils.h"
#include "exec/operator/search-groupby/SearchGroupByOperator.h"
#include "futures/Executor.h"
#include "futures/Future.h"
#include "index/Meta.h"
#include "index/Utils.h"
#include "knowhere/comp/index_param.h"
#include "pb/schema.pb.h"
#include "plan/PlanNode.h"
#include "query/ExecPlanNodeVisitor.h"
#include "query/PlanImpl.h"
#include "query/PlanProto.h"
#include "query/Utils.h"
#include "segcore/ChunkedSegmentSealedImpl.h"
#include "segcore/SegmentInterface.h"
#include "segcore/Utils.h"

namespace milvus::segcore {
namespace {

struct GroupedCandidateHit {
    float score;
    int64_t offset;
    PkType pk;
    bool has_pk{false};
    CompositeGroupKey group_key;
};

struct GroupByColumnMeta {
    FieldId field_id;
    std::string field_name;
    DataType resolved_type;
};

void
SetFieldDataElementTypeIfNeeded(milvus::proto::schema::FieldData* field_data,
                                const milvus::FieldMeta& field_meta) {
    if (field_meta.get_data_type() == milvus::DataType::ARRAY) {
        field_data->mutable_scalars()->mutable_array_data()->set_element_type(
            milvus::proto::schema::DataType(field_meta.get_element_type()));
    } else if (field_meta.get_data_type() == milvus::DataType::VECTOR_ARRAY) {
        field_data->mutable_vectors()->mutable_vector_array()->set_element_type(
            milvus::proto::schema::DataType(field_meta.get_element_type()));
    }
}

void
SerializeSearchResultData(milvus::proto::schema::SearchResultData& result_data,
                          CProto* out_proto) {
    for (auto& field_data : *result_data.mutable_fields_data()) {
        milvus::SyncFieldDataRowValidData(&field_data);
    }
    for (auto& field_data : *result_data.mutable_group_by_field_values()) {
        milvus::SyncFieldDataRowValidData(&field_data);
    }
    if (result_data.has_group_by_field_value()) {
        milvus::SyncFieldDataRowValidData(
            result_data.mutable_group_by_field_value());
    }
    const auto size = result_data.ByteSizeLong();
    if (size == 0) {
        out_proto->proto_blob = nullptr;
        out_proto->proto_size = 0;
        return;
    }
    void* buf = std::malloc(size);
    AssertInfo(buf != nullptr,
               "failed to allocate {} bytes for group-by segment iterator "
               "chunk",
               size);
    if (!result_data.SerializeToArray(buf, static_cast<int>(size))) {
        std::free(buf);
        ThrowInfo(ErrorCode::UnexpectedError,
                  "failed to serialize SearchResultData for group-by segment "
                  "iterator");
    }
    out_proto->proto_blob = buf;
    out_proto->proto_size = static_cast<int64_t>(size);
}

void
InitTypedEmptyIds(milvus::proto::schema::IDs* ids, DataType pk_type) {
    if (pk_type == DataType::INT64) {
        ids->mutable_int_id();
    } else if (IsStringDataType(pk_type)) {
        ids->mutable_str_id();
    }
}

void
AppendEmptyOutputFields(const query::Plan& output_plan,
                        milvus::proto::schema::SearchResultData* result_data) {
    const auto& schema = output_plan.schema_;
    for (auto field_id : output_plan.target_entries_) {
        const auto& field_meta = schema->operator[](field_id);
        auto field_data = field_meta.is_vector()
                              ? CreateEmptyVectorDataArray(0, field_meta)
                              : CreateEmptyScalarDataArray(0, field_meta);
        field_data->set_field_name(field_meta.get_name().get());
        SetFieldDataElementTypeIfNeeded(field_data.get(), field_meta);
        result_data->mutable_fields_data()->AddAllocated(field_data.release());
    }
}

DataType
ResolveGroupByColumnType(DataType field_type,
                         const std::optional<DataType>& json_type) {
    switch (field_type) {
        case DataType::INT8:
        case DataType::INT16:
        case DataType::INT32:
        case DataType::INT64:
        case DataType::TIMESTAMPTZ:
        case DataType::BOOL:
        case DataType::VARCHAR:
            return field_type;
        case DataType::JSON: {
            if (!json_type.has_value()) {
                return DataType::VARCHAR;
            }
            switch (json_type.value()) {
                case DataType::BOOL:
                case DataType::INT8:
                case DataType::INT16:
                case DataType::INT32:
                case DataType::INT64:
                case DataType::VARCHAR:
                    return json_type.value();
                default:
                    ThrowInfo(ErrorCode::Unsupported,
                              "unsupported json_type {} for group-by segment "
                              "iterator",
                              json_type.value());
            }
        }
        default:
            ThrowInfo(ErrorCode::Unsupported,
                      "unsupported data type {} for group-by segment iterator",
                      field_type);
    }
}

void
InitTypedGroupByScalar(milvus::proto::schema::FieldData* field_data,
                       DataType dt) {
    auto* scalars = field_data->mutable_scalars();
    switch (dt) {
        case DataType::BOOL:
            scalars->mutable_bool_data();
            break;
        case DataType::INT8:
        case DataType::INT16:
        case DataType::INT32:
            scalars->mutable_int_data();
            break;
        case DataType::INT64:
            scalars->mutable_long_data();
            break;
        case DataType::TIMESTAMPTZ:
            scalars->mutable_timestamptz_data();
            break;
        case DataType::VARCHAR:
            scalars->mutable_string_data();
            break;
        default:
            ThrowInfo(ErrorCode::Unsupported,
                      "unsupported resolved group-by data type {}",
                      dt);
    }
}

void
AppendGroupByColumns(const std::vector<GroupByColumnMeta>& columns,
                     const std::vector<GroupedCandidateHit>& hits,
                     milvus::proto::schema::SearchResultData* result_data) {
    const int n = static_cast<int>(hits.size());
    for (size_t col = 0; col < columns.size(); ++col) {
        const auto& meta = columns[col];
        auto* field_data = result_data->add_group_by_field_values();
        field_data->set_field_id(meta.field_id.get());
        field_data->set_field_name(meta.field_name);
        field_data->set_type(
            static_cast<milvus::proto::schema::DataType>(meta.resolved_type));
        InitTypedGroupByScalar(field_data, meta.resolved_type);
        if (n == 0) {
            continue;
        }
        auto* valid_data = milvus::MutableFieldDataRowValidData(field_data);
        valid_data->Reserve(n);
        switch (meta.resolved_type) {
            case DataType::BOOL: {
                auto* data = field_data->mutable_scalars()
                                 ->mutable_bool_data()
                                 ->mutable_data();
                data->Reserve(n);
                for (const auto& h : hits) {
                    const auto& val = h.group_key[col];
                    if (!val.has_value() ||
                        std::holds_alternative<std::monostate>(val.value())) {
                        valid_data->Add(false);
                        data->Add(false);
                    } else {
                        valid_data->Add(true);
                        data->Add(std::get<bool>(val.value()));
                    }
                }
                break;
            }
            case DataType::INT8: {
                auto* data = field_data->mutable_scalars()
                                 ->mutable_int_data()
                                 ->mutable_data();
                data->Reserve(n);
                for (const auto& h : hits) {
                    const auto& val = h.group_key[col];
                    if (!val.has_value() ||
                        std::holds_alternative<std::monostate>(val.value())) {
                        valid_data->Add(false);
                        data->Add(0);
                    } else {
                        valid_data->Add(true);
                        data->Add(static_cast<int32_t>(
                            std::get<int8_t>(val.value())));
                    }
                }
                break;
            }
            case DataType::INT16: {
                auto* data = field_data->mutable_scalars()
                                 ->mutable_int_data()
                                 ->mutable_data();
                data->Reserve(n);
                for (const auto& h : hits) {
                    const auto& val = h.group_key[col];
                    if (!val.has_value() ||
                        std::holds_alternative<std::monostate>(val.value())) {
                        valid_data->Add(false);
                        data->Add(0);
                    } else {
                        valid_data->Add(true);
                        data->Add(static_cast<int32_t>(
                            std::get<int16_t>(val.value())));
                    }
                }
                break;
            }
            case DataType::INT32: {
                auto* data = field_data->mutable_scalars()
                                 ->mutable_int_data()
                                 ->mutable_data();
                data->Reserve(n);
                for (const auto& h : hits) {
                    const auto& val = h.group_key[col];
                    if (!val.has_value() ||
                        std::holds_alternative<std::monostate>(val.value())) {
                        valid_data->Add(false);
                        data->Add(0);
                    } else {
                        valid_data->Add(true);
                        data->Add(std::get<int32_t>(val.value()));
                    }
                }
                break;
            }
            case DataType::INT64: {
                auto* data = field_data->mutable_scalars()
                                 ->mutable_long_data()
                                 ->mutable_data();
                data->Reserve(n);
                for (const auto& h : hits) {
                    const auto& val = h.group_key[col];
                    if (!val.has_value() ||
                        std::holds_alternative<std::monostate>(val.value())) {
                        valid_data->Add(false);
                        data->Add(0);
                    } else {
                        valid_data->Add(true);
                        data->Add(std::get<int64_t>(val.value()));
                    }
                }
                break;
            }
            case DataType::TIMESTAMPTZ: {
                auto* data = field_data->mutable_scalars()
                                 ->mutable_timestamptz_data()
                                 ->mutable_data();
                data->Reserve(n);
                for (const auto& h : hits) {
                    const auto& val = h.group_key[col];
                    if (!val.has_value() ||
                        std::holds_alternative<std::monostate>(val.value())) {
                        valid_data->Add(false);
                        data->Add(0);
                    } else {
                        valid_data->Add(true);
                        data->Add(std::get<int64_t>(val.value()));
                    }
                }
                break;
            }
            case DataType::VARCHAR: {
                auto* str_data =
                    field_data->mutable_scalars()->mutable_string_data();
                str_data->mutable_data()->Reserve(n);
                for (const auto& h : hits) {
                    const auto& val = h.group_key[col];
                    if (!val.has_value() ||
                        std::holds_alternative<std::monostate>(val.value())) {
                        valid_data->Add(false);
                        str_data->add_data("");
                    } else {
                        valid_data->Add(true);
                        str_data->add_data(std::get<std::string>(val.value()));
                    }
                }
                break;
            }
            default:
                ThrowInfo(ErrorCode::Unsupported,
                          "unsupported resolved group-by data type {}",
                          meta.resolved_type);
        }
    }
}

bool
CompareCandidate(const GroupedCandidateHit& lhs,
                 const GroupedCandidateHit& rhs) {
    if (lhs.score != rhs.score) {
        return lhs.score > rhs.score;
    }
    if (lhs.has_pk && rhs.has_pk) {
        return lhs.pk < rhs.pk;
    }
    return lhs.offset < rhs.offset;
}

class GroupBySegmentIterator {
 public:
    static std::unique_ptr<GroupBySegmentIterator>
    Open(const SegmentInterface* raw_segment,
         const query::Plan* plan,
         const query::PlaceholderGroup* phg,
         Timestamp timestamp,
         int32_t consistency_level,
         Timestamp collection_ttl,
         int64_t entity_ttl_physical_time_us,
         bool enable_expr_cache,
         int64_t full_topk,
         int64_t batch_size,
         const folly::CancellationToken& cancel_token,
         const tracer::TraceContext& trace_ctx,
         tracer::SpanPtr span) {
        if (full_topk <= 0) {
            ThrowInfo(ErrorCode::InvalidParameter,
                      "group-by segment iterator full_topk must be positive, "
                      "got {}",
                      full_topk);
        }
        if (batch_size <= 0) {
            ThrowInfo(ErrorCode::InvalidParameter,
                      "group-by segment iterator batch_size must be positive, "
                      "got {}",
                      batch_size);
        }
        if (raw_segment == nullptr ||
            raw_segment->type() != SegmentType::Sealed) {
            ThrowInfo(ErrorCode::Unsupported,
                      "group-by segment iterator supports sealed segments "
                      "only");
        }
        auto* sealed =
            dynamic_cast<const ChunkedSegmentSealedImpl*>(raw_segment);
        if (sealed == nullptr) {
            ThrowInfo(ErrorCode::Unsupported,
                      "segment {} is not ChunkedSegmentSealedImpl",
                      raw_segment->get_segment_id());
        }
        if (plan == nullptr || plan->plan_node_ == nullptr ||
            plan->schema_ == nullptr || phg == nullptr || phg->size() != 1) {
            ThrowInfo(ErrorCode::Unsupported,
                      "group-by segment iterator requires a single placeholder "
                      "group");
        }
        if (plan->schema_->is_external_collection()) {
            ThrowInfo(ErrorCode::Unsupported,
                      "group-by segment iterator does not support external "
                      "collections");
        }

        const auto& ph = phg->at(0);
        const auto& search_info = plan->plan_node_->search_info_;
        if (ph.num_of_queries_ <= 0 || ph.element_level_ ||
            !ph.offsets_.empty() || ph.blob_.empty()) {
            ThrowInfo(ErrorCode::Unsupported,
                      "group-by segment iterator supports row-level search "
                      "only");
        }
        if (!search_info.has_group_by() ||
            search_info.group_by_field_ids_.empty()) {
            ThrowInfo(ErrorCode::Unsupported,
                      "group-by segment iterator requires group_by");
        }
        const int64_t group_size =
            std::max<int64_t>(1, search_info.group_size_);
        const bool strict_multi_group =
            search_info.strict_group_size_ && group_size > 1;
        const bool strict_phase1_only =
            strict_multi_group &&
            search_info.strict_group_phase1_only_ &&
            !search_info.strict_group_backfill_.has_value() &&
            search_info.strict_group_strategy_ ==
                StrictGroupStrategy::PerGroup &&
            query::CanUseStrictGroupControls(search_info, ph.num_of_queries_);
        if ((strict_multi_group && !strict_phase1_only) ||
            search_info.strict_group_backfill_.has_value() ||
            search_info.iterative_filter_execution ||
            search_info.iterator_v2_info_.has_value() ||
            search_info.global_refine_enable_ ||
            search_info.search_topk_ratio_ != 0.0f ||
            search_info.refine_topk_ratio_ != 0.0f ||
            search_info.element_level() || search_info.topk_ <= 0) {
            ThrowInfo(ErrorCode::Unsupported,
                      "group-by segment iterator supports non-strict, "
                      "single-hit strict, or phase1-only strict group-by "
                      "search only");
        }
        if (index::GetValueFromConfig<float>(search_info.search_params_, RADIUS)
                .has_value() ||
            index::GetValueFromConfig<float>(search_info.search_params_,
                                             RANGE_FILTER)
                .has_value()) {
            ThrowInfo(ErrorCode::Unsupported,
                      "group-by segment iterator does not support range "
                      "search");
        }

        auto group_by_node =
            std::dynamic_pointer_cast<const plan::SearchGroupByNode>(
                plan->plan_node_->plannodes_);
        if (group_by_node == nullptr || group_by_node->sources().size() != 1 ||
            std::dynamic_pointer_cast<const plan::VectorSearchNode>(
                group_by_node->sources()[0]) == nullptr) {
            ThrowInfo(ErrorCode::Unsupported,
                      "group-by segment iterator requires SearchGroupByNode "
                      "over VectorSearchNode");
        }

        const auto pk_field_id_opt = plan->schema_->get_primary_field_id();
        AssertInfo(pk_field_id_opt.has_value(),
                   "Cannot get primary key field from schema");
        const auto pk_field_id = pk_field_id_opt.value();
        const auto& pk_meta = plan->schema_->operator[](pk_field_id);
        AssertInfo(IsPrimaryKeyDataType(pk_meta.get_data_type()),
                   "Primary key field is not INT64 or VARCHAR type");

        const auto field_id = search_info.field_id_;
        const auto& vec_meta = plan->schema_->operator[](field_id);
        if (vec_meta.get_data_type() == DataType::VECTOR_ARRAY) {
            ThrowInfo(ErrorCode::Unsupported,
                      "group-by segment iterator does not support vector array "
                      "fields");
        }

        std::vector<GroupByColumnMeta> group_by_columns;
        group_by_columns.reserve(search_info.group_by_field_ids_.size());
        for (auto gb_fid : search_info.group_by_field_ids_) {
            const auto& gb_meta = plan->schema_->operator[](gb_fid);
            if (strict_phase1_only &&
                gb_meta.get_data_type() == DataType::JSON) {
                ThrowInfo(ErrorCode::Unsupported,
                          "group-by segment iterator strict phase1 only does "
                          "not support JSON group_by field");
            }
            auto resolved_type = ResolveGroupByColumnType(
                gb_meta.get_data_type(), search_info.json_type_);
            group_by_columns.push_back(GroupByColumnMeta{
                gb_fid, std::string(gb_meta.get_name().get()), resolved_type});
        }

        const int64_t nq = ph.num_of_queries_;
        auto iter = std::make_unique<GroupBySegmentIterator>(
            sealed,
            pk_field_id,
            pk_meta,
            nq,
            full_topk,
            group_size,
            batch_size,
            PositivelyRelated(search_info.metric_type_),
            search_info,
            std::move(group_by_columns),
            plan->plan_node_->plan_options_.expr_use_json_stats);

        iter->output_plan_ = std::make_unique<query::Plan>(plan->schema_);
        iter->output_plan_->target_entries_ = plan->target_entries_;
        iter->output_plan_->target_dynamic_fields_ =
            plan->target_dynamic_fields_;
        iter->output_plan_->take_for_output_allowed_ =
            plan->take_for_output_allowed_;

        OpContext open_ctx(cancel_token);
        open_ctx.runtime_load_priority =
            milvus::proto::common::LoadPriority::HIGH;
        open_ctx.trace_span = std::move(span);

        // Validate schema and acquire a read lease strictly for Open().
        const_cast<ChunkedSegmentSealedImpl*>(sealed)->LazyCheckSchema(
            plan->schema_, &open_ctx);
        auto read_lease = sealed->AcquireReadLease(cancel_token);
        sealed->ValidateSchemaCompatibility(plan->schema_);

        if (!sealed->FieldAccessible(field_id)) {
            iter->MarkAllExhausted();
            iter->total_data_cnt_ = 0;
            iter->RecordOpenStorageCost(open_ctx);
            return iter;
        }

        const auto* internal_seg =
            static_cast<const SegmentInternalInterface*>(sealed);
        const auto active_count = internal_seg->get_active_count(timestamp);
        if (active_count == 0) {
            iter->MarkAllExhausted();
            iter->total_data_cnt_ = 0;
            iter->RecordOpenStorageCost(open_ctx);
            return iter;
        }

        iter->read_snapshot_ = sealed->CaptureReadSnapshot();
        iter->total_data_cnt_ = active_count;

        const auto effective_ttl_physical_us =
            entity_ttl_physical_time_us > 0
                ? entity_ttl_physical_time_us
                : static_cast<int64_t>(TimestampToPhysicalMs(timestamp)) * 1000;
        auto prefilter_plan = query::ProtoParser::ExtractFilterOnlyPlan(
            plan->plan_node_->plannodes_);
        if (prefilter_plan != nullptr) {
            auto plan_fragment = plan::PlanFragment(prefilter_plan);
            auto query_context = std::make_shared<exec::QueryContext>(
                DEAFULT_QUERY_ID,
                sealed,
                active_count,
                timestamp,
                collection_ttl,
                consistency_level,
                plan->plan_node_->plan_options_,
                std::make_shared<exec::QueryConfig>(),
                nullptr,
                std::unordered_map<std::string,
                                   std::shared_ptr<exec::BaseConfig>>(),
                effective_ttl_physical_us);
            query_context->set_read_snapshot(iter->read_snapshot_);
            if (enable_expr_cache) {
                query_context->set_enable_expr_cache(true);
                query_context->set_enable_sub_expr_cache_write(false);
            }
            query_context->set_op_context(&open_ctx);

            auto row = query::ExecPlanNodeVisitor::ExecuteTask(plan_fragment,
                                                               query_context);
            if (query_context->bitset_is_element_level()) {
                ThrowInfo(ExprInvalid,
                          "element-level filter bitset cannot be used for "
                          "row-level vector search");
            }
            if (!query_context->get_all_rows_visible()) {
                if (row == nullptr) {
                    iter->MarkAllExhausted();
                    iter->total_data_cnt_ = 0;
                    iter->RecordOpenStorageCost(open_ctx);
                    return iter;
                }
                auto col_input = exec::GetColumnVector(row);
                AssertInfo(col_input != nullptr,
                           "group-by segment iterator pre-filter output is "
                           "null");
                TargetBitmapView view(col_input->GetRawData(),
                                      col_input->size());
                if (view.all()) {
                    iter->MarkAllExhausted();
                    iter->total_data_cnt_ = 0;
                    iter->RecordOpenStorageCost(open_ctx);
                    return iter;
                }
                iter->filter_col_owner_ = std::move(col_input);
                iter->filter_bitset_ =
                    BitsetView(reinterpret_cast<const uint8_t*>(
                                   iter->filter_col_owner_->GetRawData()),
                               iter->filter_col_owner_->size());
                iter->total_data_cnt_ =
                    static_cast<int64_t>(iter->filter_bitset_.size());
            }
        }

        // Own a private copy of the query vectors so PlaceholderGroup can be
        // deleted as soon as Open() returns.
        iter->query_blob_ = ph.blob_;

        SearchInfo open_search_info = search_info;
        open_search_info.topk_ = full_topk;
        open_search_info.group_size_ = group_size;
        open_search_info.strict_group_size_ = strict_phase1_only;
        open_search_info.strict_group_phase1_only_ = strict_phase1_only;
        open_search_info.trace_ctx_ = trace_ctx;
        iter->phase1_candidate_limit_ =
            strict_phase1_only
                ? query::StrictGroupPhase1CandidateLimit(open_search_info)
                : 0;

        iter->iter_op_ctx_ = std::make_unique<OpContext>(
            iter->iter_cancel_source_.getToken());
        iter->iter_op_ctx_->runtime_load_priority =
            milvus::proto::common::LoadPriority::HIGH;
        iter->iter_op_ctx_->trace_span = open_ctx.trace_span;
        milvus::Defer clear_open_span([&]() {
            if (iter->iter_op_ctx_ != nullptr) {
                iter->iter_op_ctx_->trace_span = nullptr;
            }
        });
        folly::CancellationCallback open_cancel_cb(cancel_token, [&]() {
            iter->iter_cancel_source_.requestCancellation();
        });

        auto opened =
            sealed->OpenGroupByVectorIterators(iter->read_snapshot_,
                                               open_search_info,
                                               iter->query_blob_.data(),
                                               nq,
                                               iter->filter_bitset_,
                                               iter->iter_op_ctx_.get());
        iter->used_interim_index_ = opened.used_interim_index;
        iter->resource_pins_ = std::move(opened.resource_pins);
        for (int64_t q = 0; q < nq; ++q) {
            auto& qs = iter->queries_[static_cast<size_t>(q)];
            qs.iterator = std::move(opened.iterators[static_cast<size_t>(q)]);
            if (qs.iterator == nullptr) {
                qs.exhausted = true;
            }
        }
        iter->RecordOpenStorageCost(open_ctx);
        iter->open_scanned_remote_bytes_ +=
            iter->iter_op_ctx_->storage_usage.scanned_cold_bytes.exchange(0);
        iter->open_scanned_total_bytes_ +=
            iter->iter_op_ctx_->storage_usage.scanned_total_bytes.exchange(0);
        return iter;
    }

    std::unique_ptr<CSearchSegmentIteratorChunk>
    Next(const folly::CancellationToken& cancel_token,
         tracer::SpanPtr span,
         int64_t min_query_index) {
        auto chunk = std::make_unique<CSearchSegmentIteratorChunk>();
        std::memset(chunk.get(), 0, sizeof(CSearchSegmentIteratorChunk));
        chunk->used_interim_index = used_interim_index_;

        AdvancePastSkippedQueries(min_query_index);

        if (cur_q_ >= nq_) {
            chunk->phase1_truncated = phase1_truncated_;
            if (!emitted_any_chunk_) {
                FillEmptyMetadataChunk(chunk.get());
                emitted_any_chunk_ = true;
                return chunk;
            }
            chunk->eof = true;
            return chunk;
        }

        // Acquire SegmentReadLease strictly for this pull so long idle pauses
        // never block sealed segment publication.
        auto read_lease = segment_->AcquireReadLease(cancel_token);
        folly::CancellationCallback next_cancel_cb(cancel_token, [&]() {
            iter_cancel_source_.requestCancellation();
        });
        if (iter_op_ctx_ != nullptr) {
            iter_op_ctx_->trace_span = span;
        }
        milvus::Defer clear_next_span([&]() {
            if (iter_op_ctx_ != nullptr) {
                iter_op_ctx_->trace_span = nullptr;
            }
        });
        OpContext pull_ctx(cancel_token);
        pull_ctx.runtime_load_priority =
            milvus::proto::common::LoadPriority::HIGH;
        pull_ctx.trace_span = span;

        // Construct MultiFieldDataGetter per pull so SealedDataGetter's
        // OpContext pointer stays valid and chunk pins are released between
        // pulls.
        exec::MultiFieldDataGetter data_getter(&pull_ctx,
                                               *segment_,
                                               search_info_.group_by_field_ids_,
                                               search_info_.json_path_,
                                               search_info_.json_type_,
                                               search_info_.strict_cast_,
                                               read_snapshot_.get(),
                                               use_json_stats_);

        int64_t pulled_count = 0;
        int64_t emit_q = -1;
        std::vector<GroupedCandidateHit> accepted;
        accepted.reserve(static_cast<size_t>(batch_size_));
        CompositeGroupKey scratch_key;

        while (cur_q_ < nq_) {
            auto& qs = queries_[static_cast<size_t>(cur_q_)];
            if (qs.exhausted || qs.iterator == nullptr ||
                qs.group_map.IsGroupResEnough()) {
                ReleaseQueryState(qs);
                ++cur_q_;
                continue;
            }

            accepted.clear();
            auto budget_exhausted = [&]() {
                return phase1_candidate_limit_ > 0 &&
                       qs.consumed_candidates >= phase1_candidate_limit_;
            };
            while (static_cast<int64_t>(accepted.size()) < batch_size_ &&
                   qs.iterator->HasNext() && !qs.group_map.IsGroupResEnough() &&
                   !budget_exhausted()) {
                CheckCancellation(&pull_ctx,
                                  segment_->get_segment_id(),
                                  "GroupBySegmentIteratorNext");
                auto offset_dis_pair = qs.iterator->Next();
                AssertInfo(offset_dis_pair.has_value(),
                           "Wrong state! iterator cannot return valid result "
                           "whereas it still tells hasNext");
                ++pulled_count;
                ++qs.consumed_candidates;

                const int64_t row_offset = offset_dis_pair.value().first;
                if (row_offset < 0 || row_offset == INVALID_SEG_OFFSET) {
                    continue;
                }
                const float raw_dis = offset_dis_pair.value().second;
                const float score = positively_related_ ? raw_dis : -raw_dis;

                data_getter.GetInto(row_offset, scratch_key);
                if (qs.group_map.Push(scratch_key)) {
                    accepted.push_back(
                        GroupedCandidateHit{score,
                                            row_offset,
                                            std::monostate{},
                                            false,
                                            std::move(scratch_key)});
                }
            }

            const bool hit_budget =
                budget_exhausted() && !qs.group_map.IsGroupResEnough();
            if (hit_budget) {
                phase1_truncated_ = true;
            }
            const bool done_with_query = qs.group_map.IsGroupResEnough() ||
                                         !qs.iterator->HasNext() || hit_budget;
            if (done_with_query) {
                ReleaseQueryState(qs);
            }

            if (accepted.empty()) {
                ++cur_q_;
                continue;
            }

            emit_q = cur_q_;
            if (done_with_query) {
                ++cur_q_;
            }
            break;
        }

        chunk->pulled_count = pulled_count;
        chunk->phase1_truncated = phase1_truncated_;

        const int64_t iter_remote_bytes =
            iter_op_ctx_ != nullptr
                ? iter_op_ctx_->storage_usage.scanned_cold_bytes.exchange(0)
                : 0;
        const int64_t iter_total_bytes =
            iter_op_ctx_ != nullptr
                ? iter_op_ctx_->storage_usage.scanned_total_bytes.exchange(0)
                : 0;

        if (emit_q < 0 || accepted.empty()) {
            const auto remote_bytes =
                pull_ctx.storage_usage.scanned_cold_bytes.load() +
                iter_remote_bytes;
            const auto total_bytes =
                pull_ctx.storage_usage.scanned_total_bytes.load() +
                iter_total_bytes;
            if (!emitted_any_chunk_) {
                FillEmptyMetadataChunk(chunk.get());
                chunk->scanned_remote_bytes += remote_bytes;
                chunk->scanned_total_bytes += total_bytes;
                emitted_any_chunk_ = true;
                return chunk;
            }
            chunk->scanned_remote_bytes = remote_bytes;
            chunk->scanned_total_bytes = total_bytes;
            chunk->eof = true;
            return chunk;
        }

        ResolveMissingPks(accepted, &pull_ctx);
        std::sort(accepted.begin(), accepted.end(), CompareCandidate);

        const int64_t emit_n = static_cast<int64_t>(accepted.size());
        milvus::proto::schema::SearchResultData result_data;
        result_data.set_num_queries(nq_);
        result_data.set_top_k(full_topk_);
        result_data.mutable_topks()->Reserve(static_cast<int>(nq_));
        for (int64_t q = 0; q < nq_; ++q) {
            result_data.add_topks(q == emit_q ? emit_n : 0);
        }
        result_data.set_primary_field_name(pk_field_meta_.get_name().get());

        auto* ids = result_data.mutable_ids();
        const auto pk_type = pk_field_meta_.get_data_type();
        if (pk_type == DataType::INT64) {
            auto* int_ids = ids->mutable_int_id()->mutable_data();
            int_ids->Reserve(static_cast<int>(emit_n));
            for (const auto& h : accepted) {
                int_ids->Add(std::get<int64_t>(h.pk));
            }
        } else {
            auto* str_id = ids->mutable_str_id();
            str_id->mutable_data()->Reserve(static_cast<int>(emit_n));
            for (const auto& h : accepted) {
                str_id->add_data(std::get<std::string>(h.pk));
            }
        }

        auto* scores = result_data.mutable_scores();
        scores->Reserve(static_cast<int>(emit_n));
        for (const auto& h : accepted) {
            scores->Add(h.score);
        }

        AppendGroupByColumns(group_by_columns_, accepted, &result_data);

        int64_t fill_remote_bytes = 0;
        int64_t fill_total_bytes = 0;
        if (!output_plan_->target_entries_.empty()) {
            SearchResult tmp_res;
            tmp_res.segment_ = const_cast<ChunkedSegmentSealedImpl*>(segment_);
            tmp_res.read_snapshot_ = read_snapshot_;
            tmp_res.seg_offsets_.resize(static_cast<size_t>(emit_n));
            tmp_res.distances_.resize(static_cast<size_t>(emit_n));
            for (int64_t i = 0; i < emit_n; ++i) {
                tmp_res.seg_offsets_[static_cast<size_t>(i)] =
                    accepted[static_cast<size_t>(i)].offset;
                tmp_res.distances_[static_cast<size_t>(i)] =
                    accepted[static_cast<size_t>(i)].score;
            }
            static_cast<const SegmentInternalInterface*>(segment_)
                ->FillTargetEntry(output_plan_.get(), tmp_res, &pull_ctx);
            fill_remote_bytes =
                tmp_res.search_storage_cost_.scanned_remote_bytes;
            fill_total_bytes = tmp_res.search_storage_cost_.scanned_total_bytes;
            for (auto field_id : output_plan_->target_entries_) {
                const auto& field_meta =
                    output_plan_->schema_->operator[](field_id);
                auto field_data =
                    std::move(tmp_res.output_fields_data_[field_id]);
                AssertInfo(field_data != nullptr,
                           "missing output field {} in group-by segment "
                           "iterator chunk",
                           field_id.get());
                SetFieldDataElementTypeIfNeeded(field_data.get(), field_meta);
                result_data.mutable_fields_data()->AddAllocated(
                    field_data.release());
            }
        }

        const bool is_first = !emitted_any_chunk_;
        emitted_any_chunk_ = true;
        chunk->is_first_chunk = is_first;
        chunk->total_data_cnt = is_first ? total_data_cnt_ : 0;
        if (is_first) {
            result_data.set_all_search_count(total_data_cnt_);
            chunk->scanned_remote_bytes = open_scanned_remote_bytes_;
            chunk->scanned_total_bytes = open_scanned_total_bytes_;
            open_scanned_remote_bytes_ = 0;
            open_scanned_total_bytes_ = 0;
        }
        chunk->scanned_remote_bytes +=
            pull_ctx.storage_usage.scanned_cold_bytes.load() +
            iter_remote_bytes + fill_remote_bytes;
        chunk->scanned_total_bytes +=
            pull_ctx.storage_usage.scanned_total_bytes.load() +
            iter_total_bytes + fill_total_bytes;

        SerializeSearchResultData(result_data, &chunk->proto);
        return chunk;
    }

    GroupBySegmentIterator(const ChunkedSegmentSealedImpl* segment,
                           FieldId pk_field_id,
                           const FieldMeta& pk_field_meta,
                           int64_t nq,
                           int64_t full_topk,
                           int64_t group_size,
                           int64_t batch_size,
                           bool positively_related,
                           const SearchInfo& search_info,
                           std::vector<GroupByColumnMeta> group_by_columns,
                           bool use_json_stats)
        : segment_(segment),
          pk_field_id_(pk_field_id),
          pk_field_meta_(pk_field_meta),
          nq_(nq),
          full_topk_(full_topk),
          group_size_(group_size),
          batch_size_(batch_size),
          positively_related_(positively_related),
          search_info_(search_info),
          group_by_columns_(std::move(group_by_columns)),
          use_json_stats_(use_json_stats) {
        queries_.reserve(static_cast<size_t>(nq));
        for (int64_t q = 0; q < nq; ++q) {
            queries_.emplace_back(static_cast<int>(full_topk),
                                  static_cast<int>(group_size));
        }
    }

 private:
    struct QueryState {
        QueryState(int group_capacity, int group_size)
            : group_map(group_capacity, group_size, false) {
        }

        exec::CompositeGroupByMap group_map;
        std::shared_ptr<VectorIterator> iterator;
        int64_t consumed_candidates{0};
        bool exhausted{false};
    };

    void
    ReleaseQueryState(QueryState& qs) {
        qs.iterator.reset();
        qs.exhausted = true;
    }

    void
    MarkAllExhausted() {
        for (auto& qs : queries_) {
            ReleaseQueryState(qs);
        }
        cur_q_ = nq_;
    }

    void
    AdvancePastSkippedQueries(int64_t min_query_index) {
        if (min_query_index <= cur_q_) {
            return;
        }
        const int64_t target = std::min(min_query_index, nq_);
        while (cur_q_ < target) {
            ReleaseQueryState(queries_[static_cast<size_t>(cur_q_)]);
            ++cur_q_;
        }
    }

    void
    RecordOpenStorageCost(const OpContext& open_ctx) {
        open_scanned_remote_bytes_ =
            open_ctx.storage_usage.scanned_cold_bytes.load();
        open_scanned_total_bytes_ =
            open_ctx.storage_usage.scanned_total_bytes.load();
    }

    void
    ResolveMissingPks(std::vector<GroupedCandidateHit>& hits,
                      OpContext* pull_ctx) {
        std::vector<size_t> missing_idx;
        std::vector<int64_t> offsets;
        missing_idx.reserve(hits.size());
        offsets.reserve(hits.size());
        for (size_t i = 0; i < hits.size(); ++i) {
            if (!hits[i].has_pk) {
                missing_idx.push_back(i);
                offsets.push_back(hits[i].offset);
            }
        }
        if (offsets.empty()) {
            return;
        }
        auto pk_data =
            BulkSubscriptWithSnapshot(segment_,
                                      read_snapshot_,
                                      pull_ctx,
                                      pk_field_id_,
                                      pk_field_meta_,
                                      offsets.data(),
                                      static_cast<int64_t>(offsets.size()));
        AssertInfo(pk_data != nullptr,
                   "failed to resolve PKs for group-by segment iterator");
        std::vector<PkType> pks(offsets.size());
        ParsePksFromFieldData(pks, *pk_data);
        for (size_t i = 0; i < missing_idx.size(); ++i) {
            hits[missing_idx[i]].pk = std::move(pks[i]);
            hits[missing_idx[i]].has_pk = true;
        }
    }

    void
    FillEmptyMetadataChunk(CSearchSegmentIteratorChunk* chunk) {
        milvus::proto::schema::SearchResultData result_data;
        result_data.set_num_queries(nq_);
        result_data.set_top_k(full_topk_);
        result_data.mutable_topks()->Reserve(static_cast<int>(nq_));
        for (int64_t q = 0; q < nq_; ++q) {
            result_data.add_topks(0);
        }
        result_data.set_primary_field_name(pk_field_meta_.get_name().get());
        // Match Batch ReduceHelper::FilterInvalidSearchResults() +
        // GetAllSearchCount(): zero-hit segments do not contribute to
        // AllSearchCount.
        result_data.set_all_search_count(0);
        InitTypedEmptyIds(result_data.mutable_ids(),
                          pk_field_meta_.get_data_type());
        AppendGroupByColumns(group_by_columns_, {}, &result_data);
        AppendEmptyOutputFields(*output_plan_, &result_data);
        SerializeSearchResultData(result_data, &chunk->proto);
        chunk->is_first_chunk = true;
        chunk->total_data_cnt = 0;
        chunk->scanned_remote_bytes = open_scanned_remote_bytes_;
        chunk->scanned_total_bytes = open_scanned_total_bytes_;
        open_scanned_remote_bytes_ = 0;
        open_scanned_total_bytes_ = 0;
        chunk->eof = false;
    }

    // Lifetime anchors are declared BEFORE queries_ so C++ destroys
    // queries_ (and its VectorIterators) first before any borrowed snapshot,
    // index CacheSlot accessor, query vector buffer, or filter bitmap is freed.
    const ChunkedSegmentSealedImpl* segment_;
    FieldId pk_field_id_;
    FieldMeta pk_field_meta_;
    int64_t nq_;
    int64_t full_topk_;
    int64_t group_size_;
    int64_t batch_size_;
    bool positively_related_;
    SearchInfo search_info_;
    std::vector<GroupByColumnMeta> group_by_columns_;
    bool use_json_stats_{true};

    std::shared_ptr<const SegmentReadSnapshot> read_snapshot_;
    std::vector<std::shared_ptr<void>> resource_pins_;
    aligned_vector<char> query_blob_;
    ColumnVectorPtr filter_col_owner_;
    BitsetView filter_bitset_;
    std::unique_ptr<query::Plan> output_plan_;
    folly::CancellationSource iter_cancel_source_;
    std::unique_ptr<OpContext> iter_op_ctx_;

    int64_t total_data_cnt_{0};
    int64_t open_scanned_remote_bytes_{0};
    int64_t open_scanned_total_bytes_{0};
    int64_t cur_q_{0};
    int64_t phase1_candidate_limit_{0};
    bool phase1_truncated_{false};
    bool used_interim_index_{false};
    bool emitted_any_chunk_{false};

    // Must remain the last member so VectorIterators are destroyed before all
    // anchors above.
    std::vector<QueryState> queries_;
};

}  // namespace
}  // namespace milvus::segcore

extern "C" {

CFuture*
AsyncOpenGroupBySegmentIterator(CTraceContext c_trace,
                                CSegmentInterface c_segment,
                                CSearchPlan c_plan,
                                CPlaceholderGroup c_placeholder_group,
                                uint64_t timestamp,
                                int32_t consistency_level,
                                uint64_t collection_ttl,
                                uint64_t entity_ttl_physical_time_us,
                                bool enable_expr_cache,
                                int64_t full_topk,
                                int64_t batch_size) {
    auto* segment =
        static_cast<const milvus::segcore::SegmentInterface*>(c_segment);
    auto* plan = static_cast<const milvus::query::Plan*>(c_plan);
    auto* phg = reinterpret_cast<const milvus::query::PlaceholderGroup*>(
        c_placeholder_group);
    auto future =
        milvus::futures::Future<milvus::segcore::GroupBySegmentIterator>::async(
            milvus::futures::getSearchCPUExecutor(),
            milvus::futures::ExecutePriority::HIGH,
            [c_trace,
             segment,
             plan,
             phg,
             timestamp,
             consistency_level,
             collection_ttl,
             entity_ttl_physical_time_us,
             enable_expr_cache,
             full_topk,
             batch_size](folly::CancellationToken cancel_token) {
                milvus::tracer::TraceContext trace_ctx{
                    c_trace.traceID, c_trace.spanID, c_trace.traceFlags};
                auto span = milvus::tracer::StartSpan(
                    "SegCoreOpenGroupBySegmentIterator", &trace_ctx);
                milvus::tracer::SetRootSpan(span);
                milvus::Defer span_guard([&]() {
                    span->End();
                    milvus::tracer::CloseRootSpan();
                });
                auto iter = milvus::segcore::GroupBySegmentIterator::Open(
                    segment,
                    plan,
                    phg,
                    timestamp,
                    consistency_level,
                    collection_ttl,
                    entity_ttl_physical_time_us,
                    enable_expr_cache,
                    full_topk,
                    batch_size,
                    cancel_token,
                    trace_ctx,
                    span);
                return iter.release();
            });
    return static_cast<CFuture*>(static_cast<void*>(
        static_cast<milvus::futures::IFuture*>(future.release())));
}

CFuture*
AsyncNextSearchSegmentIterator(CTraceContext c_trace,
                               CSearchSegmentIterator c_iter,
                               int64_t min_query_index) {
    auto* iter = static_cast<milvus::segcore::GroupBySegmentIterator*>(c_iter);
    auto future = milvus::futures::Future<CSearchSegmentIteratorChunk>::async(
        milvus::futures::getSearchCPUExecutor(),
        milvus::futures::ExecutePriority::HIGH,
        [c_trace, iter, min_query_index](
            folly::CancellationToken cancel_token) {
            AssertInfo(iter != nullptr, "null search segment iterator");
            milvus::tracer::TraceContext trace_ctx{
                c_trace.traceID, c_trace.spanID, c_trace.traceFlags};
            auto span = milvus::tracer::StartSpan(
                "SegCoreNextGroupBySegmentIterator", &trace_ctx);
            milvus::tracer::SetRootSpan(span);
            milvus::Defer span_guard([&]() {
                span->End();
                milvus::tracer::CloseRootSpan();
            });
            auto chunk = iter->Next(cancel_token, span, min_query_index);
            return chunk.release();
        });
    return static_cast<CFuture*>(static_cast<void*>(
        static_cast<milvus::futures::IFuture*>(future.release())));
}

void
DeleteSearchSegmentIteratorChunk(CSearchSegmentIteratorChunk* chunk) {
    if (chunk == nullptr) {
        return;
    }
    if (chunk->proto.proto_blob != nullptr) {
        std::free(const_cast<void*>(chunk->proto.proto_blob));
        chunk->proto.proto_blob = nullptr;
        chunk->proto.proto_size = 0;
    }
    delete chunk;
}

void
DeleteSearchSegmentIterator(CSearchSegmentIterator c_iter) {
    delete static_cast<milvus::segcore::GroupBySegmentIterator*>(c_iter);
}

}  // extern "C"
