package lightrag.operate

import dev.langchain4j.data.message.AiMessage
import dev.langchain4j.data.message.ChatMessage
import dev.langchain4j.data.message.SystemMessage
import dev.langchain4j.data.message.UserMessage
import dev.langchain4j.model.chat.ChatModel
import dev.langchain4j.model.chat.StreamingChatModel
import dev.langchain4j.model.chat.response.ChatResponse
import dev.langchain4j.model.chat.response.StreamingChatResponseHandler
import dev.langchain4j.model.output.Response
import dev.langchain4j.model.scoring.ScoringModel
import io.mockk.coEvery
import io.mockk.coVerify
import io.mockk.every
import io.mockk.mockk
import io.mockk.slot
import kotlinx.coroutines.flow.toList
import kotlinx.coroutines.runBlocking
import lightrag.core.QueryParam
import lightrag.core.types.BaseKVStorage
import lightrag.core.types.BaseVectorStorage
import lightrag.utils.Prompts
import org.junit.Test
import kotlin.test.assertEquals
import kotlin.test.assertNotNull
import kotlin.test.assertTrue

/** Unit tests validating naive query behavior, caching, and streaming paths. */
class NaiveQueryTest {
    private fun defaultParams(
        query: String = "What is AI?",
        chatModel: ChatModel? = mockk(),
        chunks: List<Map<String, Any?>> = listOf(mapOf("content" to "AI is Artificial Intelligence", "reference_id" to "ref1")),
        tokenizer: (String) -> List<Int> = { it.map { c -> c.code } },
        decoder: (List<Int>) -> String = { list -> list.map { it.toChar() }.joinToString("") },
        globalConfig: Map<String, Any?> = emptyMap(),
        onlyNeedContext: Boolean = false,
        onlyNeedPrompt: Boolean = false,
        stream: Boolean = false,
        hashingKv: BaseKVStorage? = null,
    ): NaiveQueryParams {
        val chunksVdb = mockk<BaseVectorStorage>()
        val mockedChunks =
            chunks.map {
                it.filterValues { v -> v != null }.mapValues { entry -> entry.value!! }
            }
        coEvery { chunksVdb.query(any<String>(), any<Int>()) } returns mockedChunks
        coEvery { chunksVdb.query(any<String>(), any<Int>(), any()) } returns mockedChunks
        every { chunksVdb.cosineBetterThanThreshold } returns 0.8

        return NaiveQueryParams(
            query = query,
            chatModel = chatModel,
            globalConfig = globalConfig,
            tokenizer = tokenizer,
            decoder = decoder,
            chunksVdb = chunksVdb,
            queryParam =
                QueryParam(
                    onlyNeedContext = onlyNeedContext,
                    onlyNeedPrompt = onlyNeedPrompt,
                    stream = stream,
                    mode = "naive",
                ),
            hashingKv = hashingKv,
            systemPrompt = null,
        )
    }

    @Test
    fun `naive reranking preserves tied scores and drops low or invalid scores from references`() =
        runBlocking {
            val rows = listOf("outside", "boundary", "tied", "invalid").map { mapOf("content" to it, "file_path" to "$it.txt") }
            val scorer = ScoringModel { _, _ -> Response.from(listOf(0.49, 0.5, 0.5, Double.NaN)) }
            val params = defaultParams(chunks = rows, onlyNeedContext = true, globalConfig = mapOf("rerank_model_func" to scorer))
            val result = assertNotNull(naiveQuery(params))
            assertEquals(listOf("boundary.txt", "tied.txt"), result.referenceList.map { it["file_path"] })
            val filtered = assertNotNull(naiveQuery(params.copy(globalConfig = params.globalConfig + ("min_rerank_score" to 0.6))))
            assertTrue(filtered.referenceList.isEmpty())
        }

    @Test
    fun `reranking falls back on provider failure or unaligned scores and propagates cancellation`() {
        val rows = listOf(mapOf("content" to "A"), mapOf("content" to "B"))
        val param = QueryParam(chunkTopK = 1)
        val config = mapOf("min_rerank_score" to 2.0)
        assertEquals(rows.take(1), rankChunks("query", rows, param, config))
        for (model in listOf(
            ScoringModel { _, _ -> error("provider unavailable") },
            ScoringModel { _, _ -> Response.from(listOf(0.9)) },
            ScoringModel { _, _ -> Response.from(listOf(Double.NaN, Double.NEGATIVE_INFINITY)) },
        )) {
            assertEquals(rows.take(1), rankChunks("query", rows, param, config + ("rerank_model_func" to model)))
        }
        val scorer = ScoringModel { _, _ -> Response.from(listOf(1.0, 3.0)) }
        assertEquals(
            listOf(rows[1] + ("rerank_score" to 3.0)),
            rankChunks(
                "query",
                rows,
                param.copy(chunkTopK = 2),
                config + ("rerank_model_func" to scorer),
            ),
        )
        val cancelled = ScoringModel { _, _ -> throw kotlinx.coroutines.CancellationException("cancelled") }
        kotlin.test.assertFailsWith<kotlinx.coroutines.CancellationException> {
            rankChunks("query", rows, param, mapOf("rerank_model_func" to cancelled))
        }
    }

    /** Ensures blank queries return the fail response prompt. */
    @Test
    fun `returns fail response when query is blank`() =
        runBlocking {
            val params = defaultParams(query = "")
            val result = naiveQuery(params)
            assertNotNull(result)
            assertEquals(Prompts.FAIL_RESPONSE, result.content)
        }

    /** Verifies an error is surfaced when no chat model is configured. */
    @Test
    fun `returns error when chat model is missing`() =
        runBlocking {
            val params = defaultParams(chatModel = null)
            val result = naiveQuery(params)
            assertNotNull(result)
            assertNotNull(result.content)
            assertTrue(result.content.contains("Error: No LLM model configured"))
        }

    /** Confirms null is returned when no chunks are retrieved for a query. */
    @Test
    fun `returns null when no chunks found`() =
        runBlocking {
            val params = defaultParams(chunks = emptyList())
            val result = naiveQuery(params)
            assertEquals(null, result)
        }

    /** Checks that context-only requests return chunk context and references. */
    @Test
    fun `returns context only when onlyNeedContext is true`() {
        runBlocking {
            val base = defaultParams(onlyNeedContext = true)
            val params = base.copy(queryParam = base.queryParam.copy(topK = 1, chunkTopK = 4))
            val result = naiveQuery(params)
            coVerify { params.chunksVdb.query(params.query, 4) }
            assertNotNull(result)
            assertNotNull(result.content)
            assertTrue(result.content.contains("ref1") || result.content.contains("AI is Artificial Intelligence"))
            assertNotNull(result.rawData)
        }
    }

    /** Checks that prompt-only requests return the constructed prompt and references. */
    @Test
    fun `returns prompt only when onlyNeedPrompt is true`() {
        runBlocking {
            val params = defaultParams(onlyNeedPrompt = true)
            val result = naiveQuery(params)
            assertNotNull(result)
            assertNotNull(result.content)
            assertTrue(result.content.contains("---User Query---"))
            assertNotNull(result.rawData)
        }
    }

    @Test
    fun `chunks from one file share a resolvable reference ID`() {
        val (references, chunks) =
            generateReferenceListFromChunks(
                listOf(
                    mapOf("content" to "first", "file_path" to "same.txt"),
                    mapOf("content" to "second", "file_path" to "same.txt"),
                    mapOf("content" to "third", "file_path" to "other.txt"),
                ),
            )

        assertEquals(listOf("1", "2"), references.map { it["reference_id"] })
        assertEquals(listOf("1", "1", "2"), chunks.map { it["reference_id"] })
    }

    /** Ensures cached responses are returned when LLM cache is enabled and populated. */
    @Test
    fun `returns cached result if present`() =
        runBlocking {
            val mockKv = mockk<BaseKVStorage>()
            val params = defaultParams(globalConfig = mapOf("enable_llm_cache" to true), hashingKv = mockKv)

            coEvery { mockKv.getById(any()) } returns
                mapOf(
                    "content" to "Cached response",
                    "create_time" to 123456789L,
                )

            val result = naiveQuery(params)
            assertNotNull(result)
            assertEquals("Cached response", result.content)
            val model = mockk<ChatModel>()
            val contextual =
                params.copy(
                    chatModel = model,
                    queryParam =
                        params.queryParam.copy(
                            conversationHistory =
                                listOf(
                                    mapOf("role" to "user", "content" to "previous"),
                                ),
                        ),
                )
            every { model.chat(any<List<ChatMessage>>()) } returns ChatResponse.builder().aiMessage(AiMessage("contextual answer")).build()
            assertEquals("contextual answer", naiveQuery(contextual)?.content)
            coVerify(exactly = 1) { mockKv.getById(any()) }
            coVerify(exactly = 0) { mockKv.upsert(any()) }
        }

    /** Confirms the LLM is invoked and its response is surfaced when no cache exists. */
    @Test
    fun `calls LLM and returns its response`() =
        runBlocking {
            val mockModel = mockk<ChatModel>()
            every { mockModel.chat(any<List<ChatMessage>>()) } returns ChatResponse.builder().aiMessage(AiMessage("LLM answer")).build()
            val params = defaultParams(chatModel = mockModel)
            val result = naiveQuery(params)
            assertNotNull(result)
            assertNotNull(result.content)
            assertTrue(result.content.contains("LLM answer"))
        }

    /** Verifies streaming responses are produced when a streaming-capable model is provided. */
    @Test
    fun `returns streaming response when stream is true and model supports it`() =
        runBlocking {
            val streamingModel = mockk<ChatModel>(moreInterfaces = arrayOf(StreamingChatModel::class))
            val streamingModelCast = streamingModel as StreamingChatModel

            val handlerSlot = slot<StreamingChatResponseHandler>()
            every { streamingModelCast.chat(any<List<ChatMessage>>(), capture(handlerSlot)) } answers {
                assertEquals(
                    listOf(SystemMessage("\n\nprefix instructions"), AiMessage("history"), UserMessage("What is AI?")),
                    firstArg<List<ChatMessage>>(),
                )
                handlerSlot.captured.onPartialResponse("token1")
                handlerSlot.captured.onCompleteResponse(ChatResponse.builder().aiMessage(AiMessage("streamed")).build())
            }

            val base = defaultParams(chatModel = streamingModel, stream = true, globalConfig = mapOf("user_prompt_prefix" to "prefix "))
            val params =
                base.copy(
                    queryParam =
                        base.queryParam.copy(
                            systemPrompt = "{user_prompt}",
                            userPrompt = "instructions",
                            conversationHistory =
                                listOf(
                                    mapOf("role" to "assistant", "content" to "history"),
                                ),
                        ),
                )
            val result = naiveQuery(params)
            assertNotNull(result)
            assertTrue(result.isStreaming)
            assertEquals(listOf("token1"), result.responseIterator?.toList())
            val preview =
                naiveQuery(
                    params.copy(
                        queryParam = params.queryParam.copy(onlyNeedContext = true, onlyNeedPrompt = true, disableUserPromptPrefix = true),
                    ),
                )
            assertEquals("\n\ninstructions\n\n---User Query---\n\nWhat is AI?", preview?.content)
        }
}
