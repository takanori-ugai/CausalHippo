package lightrag.operate

import dev.langchain4j.data.segment.TextSegment
import dev.langchain4j.model.scoring.ScoringModel
import io.github.oshai.kotlinlogging.KotlinLogging
import kotlinx.coroutines.CancellationException
import lightrag.core.QueryParam

private val logger = KotlinLogging.logger {}

/** Score the complete candidate list before applying the final count and token budgets. */
internal fun rankChunks(
    query: String,
    chunks: List<Map<String, Any?>>,
    param: QueryParam,
    config: Map<String, Any?>,
): List<Map<String, Any?>> {
    var ranked = chunks
    if (param.enableRerank && chunks.isNotEmpty()) {
        val model = config["rerank_model_func"] as? ScoringModel
        if (model != null && query.isNotBlank()) {
            try {
                val documents = chunks.map { TextSegment.from(it.getValue("content").toString()) }
                val scores = model.scoreAll(documents, query).content()
                // The scoring API returns one score per input, in input order.
                if (scores.size == chunks.size) {
                    val scored = chunks.indices.filter { scores[it]?.isFinite() == true }.sortedByDescending { scores[it] }
                    if (scored.isNotEmpty()) ranked = scored.map { chunks[it] + ("rerank_score" to scores[it]) }
                }
            } catch (ex: CancellationException) {
                throw ex
            } catch (ex: Exception) {
                logger.warn(ex) { "LightRAG chunk reranking failed. Keeping retrieval order." }
            }
        }
        val minimum = (config["min_rerank_score"] as? Number)?.toDouble() ?: 0.5
        if (minimum > 0) ranked = ranked.filter { ((it["rerank_score"] as? Number)?.toDouble() ?: 1.0) >= minimum }
    }
    return if (param.chunkTopK > 0) ranked.take(param.chunkTopK) else ranked
}
