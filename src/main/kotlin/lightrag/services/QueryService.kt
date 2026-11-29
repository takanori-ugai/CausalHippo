package lightrag.services

import dev.langchain4j.model.chat.ChatModel
import dev.langchain4j.model.chat.StreamingChatModel
import io.github.oshai.kotlinlogging.KotlinLogging
import lightrag.core.QueryParam
import lightrag.core.QueryResult
import lightrag.core.types.BaseKVStorage
import lightrag.operate.NaiveQueryParams
import lightrag.operate.QueryProcessor
import lightrag.operate.naiveQuery

private val logger = KotlinLogging.logger {}

/**
 * Routes query requests to the appropriate query processor based on mode (KG-aware, naive, or bypass).
 */
class QueryService(
    private val storageManager: StorageManager,
    private val chatModel: ChatModel,
    private val hashingKv: BaseKVStorage?,
    private val globalConfig: Map<String, Any?>,
    private val tokenizer: (String) -> List<Int>,
    private val decoder: (List<Int>) -> String,
    private val streamingChatModel: StreamingChatModel? = null,
) {
    private val queryProcessor = processorFor(storageManager)

    private fun processorFor(stores: StorageManager) =
        QueryProcessor(
            knowledgeGraphInst = stores.chunkEntityRelationGraph,
            entitiesVdb = stores.entitiesVdb,
            relationshipsVdb = stores.relationshipsVdb,
            textChunksDb = stores.textChunks,
            chatModel = chatModel,
            streamingChatModel = streamingChatModel,
            hashingKv = hashingKv,
            globalConfig = globalConfig,
        )

    internal suspend fun queryPublishedIndex(
        stores: StorageManager,
        query: String,
        param: QueryParam,
    ): QueryResult? {
        if (param.mode == "naive") return queryChunks(query, param, stores)
        return processorFor(stores).kgQuery(query, param, chunksVdb = stores.chunksVdb)
    }

    internal suspend fun queryChunks(
        query: String,
        param: QueryParam,
        stores: StorageManager = storageManager,
        candidates: List<Map<String, Any?>>? = null,
    ): QueryResult? =
        naiveQuery(
            NaiveQueryParams(
                query = query,
                chunksVdb = stores.chunksVdb,
                queryParam = param,
                globalConfig = globalConfig,
                chatModel = chatModel,
                streamingChatModel = streamingChatModel,
                hashingKv = hashingKv,
                tokenizer = tokenizer,
                decoder = decoder,
            ),
            candidates,
        )

    /**
     * Queries the LightRAG system.
     * @param query The query to execute.
     * @param param The query parameters.
     * @return The query result.
     */
    suspend fun query(
        query: String,
        param: QueryParam,
    ): QueryResult? =
        when (param.mode) {
            "local", "global", "hybrid", "mix" -> {
                queryProcessor.kgQuery(
                    query = query,
                    queryParam = param,
                    chunksVdb = storageManager.chunksVdb,
                )
            }

            "naive" -> {
                queryChunks(query, param)
            }

            "bypass" -> {
                val content =
                    when {
                        param.onlyNeedContext -> ""
                        param.onlyNeedPrompt -> query
                        else -> chatModel.chat(query)
                    }
                QueryResult(
                    content = content,
                    rawData =
                        mapOf("data" to mapOf("context" to emptyList<String>(), "references" to emptyList<String>())),
                )
            }

            else -> {
                logger.error { "Unsupported query mode: ${param.mode}" }
                null
            }
        }
}
