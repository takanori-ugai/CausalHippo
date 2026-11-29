package lightrag.operate

import dev.langchain4j.data.message.AiMessage
import dev.langchain4j.data.message.ChatMessage
import dev.langchain4j.data.message.SystemMessage
import dev.langchain4j.data.message.UserMessage
import dev.langchain4j.model.chat.ChatModel
import dev.langchain4j.model.chat.request.ChatRequest
import dev.langchain4j.model.chat.response.ChatResponse
import dev.langchain4j.model.output.Response
import dev.langchain4j.model.scoring.ScoringModel
import io.mockk.coEvery
import io.mockk.coVerify
import io.mockk.every
import io.mockk.mockk
import io.mockk.slot
import kotlinx.coroutines.runBlocking
import lightrag.TestEmbeddings
import lightrag.core.Constants
import lightrag.core.QueryParam
import lightrag.core.types.BaseGraphStorage
import lightrag.core.types.BaseKVStorage
import lightrag.core.types.BaseVectorStorage
import org.junit.Test
import kotlin.test.assertEquals
import kotlin.test.assertNotNull
import kotlin.test.assertTrue

class QueryProcessorTest {
    private val graph = mockk<BaseGraphStorage>(relaxed = true)
    private val entities = mockk<BaseVectorStorage>(relaxed = true)
    private val relations = mockk<BaseVectorStorage>(relaxed = true)
    private val textChunks = mockk<BaseKVStorage>(relaxed = true)
    private val chat = mockk<ChatModel>(relaxed = true)
    private val processor = QueryProcessor(graph, entities, relations, textChunks, chat, null, emptyMap())

    @Test
    fun `a constrained global context keeps its retrieved relationship ahead of expanded endpoints`() =
        runBlocking {
            coEvery { relations.query("theme", any()) } returns listOf(mapOf("src_id" to "A", "tgt_id" to "B"))
            coEvery { graph.getEdgesBatch(any()) } returns mapOf(("A" to "B") to mapOf("description" to "important link ".repeat(30)))
            coEvery { graph.getNodesBatch(any()) } returns mapOf("A" to mapOf("description" to "expanded endpoint ".repeat(90)))
            val param = QueryParam(mode = "global", onlyNeedContext = true, hlKeywords = listOf("theme"))
            val endpointsOnly = assertNotNull(processor.kgQuery("q", param.copy(maxRelationTokens = 0), "{context_data}")?.content)
            val budget = 201 + shared.chunking.countTokensWithJTokKit(endpointsOnly)
            val constrained = assertNotNull(processor.kgQuery("q", param.copy(maxTotalTokens = budget), "{context_data}")?.content)
            assertTrue("important link" in constrained)
            assertTrue("expanded endpoint" !in constrained)
        }

    @Test
    fun `each graph mode renders only its retained sources and previews the same prompt evidence`() =
        runBlocking {
            coEvery { entities.query("name", any()) } returns listOf(mapOf("entity_name" to "A"))
            coEvery { relations.query("theme", any()) } returns listOf(mapOf("src_id" to "B", "tgt_id" to "C"))
            val nodes = mapOf("A" to mapOf("source_id" to "local"), "B" to mapOf("description" to "endpoint"), "C" to emptyMap())
            coEvery { graph.getNodesBatch(any()) } answers { nodes.filterKeys { it in firstArg<List<String>>() } }
            coEvery { graph.getEdgesBatch(any()) } returns
                mapOf(("B" to "C") to mapOf("source_id" to "global", "description" to "global relationship"))
            coEvery { textChunks.getById(any()) } answers
                { mapOf("content" to "chunk-" + firstArg<String>(), "file_path" to firstArg<String>()) }
            val vector = mockk<BaseVectorStorage>()
            coEvery { vector.query("question", 4) } returns
                listOf(mapOf("id" to "direct", "content" to "chunk-direct", "file_path" to "direct"))
            val modes =
                mapOf(
                    "local" to listOf("local"),
                    "global" to listOf("global"),
                    "hybrid" to listOf("local", "global"),
                    "mix" to listOf("direct", "local", "global"),
                )
            val cache = mockk<BaseKVStorage>()
            val kg =
                QueryProcessor(
                    graph,
                    entities,
                    relations,
                    textChunks,
                    chat,
                    cache,
                    mapOf(
                        "kg_chunk_pick_method" to "WEIGHT",
                        "enable_llm_cache" to true,
                    ),
                )
            val sent = slot<List<ChatMessage>>()
            val answer = "The user asked a question about the model. ".repeat(100)
            every { chat.chat(capture(sent)) } returns ChatResponse.builder().aiMessage(AiMessage(answer)).build()
            for ((mode, expected) in modes) {
                val param =
                    QueryParam(
                        mode = mode,
                        systemPrompt = "{response_type}{user_prompt}\n{context_data}",
                        responseType = "brief",
                        userPrompt = "cite {context_data}",
                        conversationHistory =
                            listOf(
                                mapOf("role" to "user", "content" to "earlier"),
                                mapOf(
                                    "role" to "assistant",
                                    "content" to "reply",
                                ),
                            ),
                        llKeywords = listOf("name"),
                        hlKeywords = listOf("theme"),
                        topK = 4,
                        chunkTopK = 0,
                        onlyNeedContext = true,
                    )
                val context = assertNotNull(kg.kgQuery("question", param, chunksVdb = vector))
                val prompt =
                    assertNotNull(kg.kgQuery("question", param.copy(onlyNeedPrompt = true), chunksVdb = vector))
                val system = "brief\n\ncite {context_data}\n${context.content}"
                assertEquals("$system\n\n---User Query---\n\nquestion", prompt.content, mode)
                assertEquals(answer, kg.kgQuery("question", param.copy(onlyNeedContext = false), chunksVdb = vector)?.content, mode)
                assertEquals(
                    listOf(SystemMessage(system), UserMessage("earlier"), AiMessage("reply"), UserMessage("question")),
                    sent.captured,
                    mode,
                )
                assertEquals(expected, context.referenceList.map { it["file_path"] }, mode)
                assertEquals(context.rawData, prompt.rawData, mode)
                assertTrue(assertNotNull(prompt.content).contains(assertNotNull(context.content)), mode)
                for (id in listOf("local", "global", "direct")) assertEquals(id in expected, "chunk-$id" in context.content.orEmpty(), mode)
            }
            coVerify(exactly = 3) { vector.query(any(), any()) }
            coVerify(exactly = 0) { cache.getById(any()) }
            coVerify(exactly = 0) { cache.upsert(any()) }
        }

    @Test
    fun `context uses source references and never expands placeholders in evidence`() =
        runBlocking {
            val ids = listOf("single", "one", "two", "unknown")
            coEvery { entities.query("term", any()) } returns listOf(mapOf("entity_name" to "A"))
            coEvery { graph.getNodesBatch(listOf("A")) } returns
                mapOf(
                    "A" to
                        mapOf(
                            "description" to "{text_chunks_str}",
                            "entity_type" to "Person",
                            "source_id" to ids.joinToString(Constants.GRAPH_FIELD_SEP),
                        ),
                )
            coEvery { textChunks.getById(any()) } answers {
                val id = firstArg<String>()
                mapOf(
                    "content" to "$id {reference_list_str}",
                    "file_path" to
                        when (id) {
                            "single" -> "first.txt"
                            "unknown" -> "unknown_source"
                            else -> "second.txt"
                        },
                )
            }
            val params = QueryParam(mode = "local", onlyNeedContext = true, llKeywords = listOf("term"))
            val result = assertNotNull(processor.kgQuery("question", params))
            assertEquals(listOf("second.txt", "first.txt"), result.referenceList.map { it["file_path"] })
            val rows = result.rawData?.get("chunks") as List<*>
            assertEquals(listOf("2", "1", "1", ""), rows.map { (it as Map<*, *>)["reference_id"] })
            assertTrue(result.content.orEmpty().contains(""""type":"Person""""))
            assertTrue(result.content.orEmpty().contains("{text_chunks_str}"))
            assertTrue(result.content.orEmpty().contains("single {reference_list_str}"))
            val oversized = "template ".repeat(1000) + "{context_data}"
            assertEquals("", processor.kgQuery("question", params.copy(maxTotalTokens = 700), oversized)?.content)
        }

    @Test
    fun `mix reranks all combined sources before the final chunk limit and builds matching references`() =
        runBlocking {
            val vectors = mockk<BaseVectorStorage>()
            coEvery { vectors.query("question", 1) } returns listOf(mapOf("id" to "vector", "content" to "vector hit"))
            coEvery { entities.query("term", any()) } returns listOf(mapOf("entity_name" to "A"))
            coEvery { graph.getNodesBatch(listOf("A")) } returns mapOf("A" to mapOf("source_id" to "linked"))
            coEvery { textChunks.getById("linked") } returns mapOf("content" to "graph hit", "file_path" to "graph.txt")
            val scorer =
                ScoringModel { docs, query ->
                    assertEquals("question", query)
                    assertEquals(listOf("vector hit", "graph hit"), docs.map { it.text() })
                    Response.from(listOf(0.1, 0.9))
                }
            val config = mapOf("rerank_model_func" to scorer, "kg_chunk_pick_method" to "WEIGHT")
            val mixed = QueryProcessor(graph, entities, relations, textChunks, chat, null, config)
            val param = QueryParam(mode = "mix", onlyNeedContext = true, llKeywords = listOf("term"), chunkTopK = 1)
            val result = assertNotNull(mixed.kgQuery("question", param, chunksVdb = vectors))
            val row = (result.rawData?.get("chunks") as List<*>).single() as Map<*, *>
            assertEquals("linked", row["id"])
            assertEquals(0.9, row["rerank_score"])
            assertEquals("graph.txt", result.referenceList.single()["file_path"])
            val disabled = assertNotNull(mixed.kgQuery("question", param.copy(enableRerank = false), chunksVdb = vectors))
            assertTrue("vector hit" in disabled.content.orEmpty())
        }

    @Test
    fun `related chunks use cosine order and graph support when vectors are incomplete`() =
        runBlocking {
            val rows =
                listOf(listOf("first", "shared", "best"), listOf("shared", "other")).map {
                    mapOf("source_id" to it.joinToString(Constants.GRAPH_FIELD_SEP))
                }
            val vectors = mockk<BaseVectorStorage>()
            every { vectors.embeddingFunc } returns TestEmbeddings.mockEmbeddingModel(default = listOf(1f, 0f))
            val stored = mapOf("first" to listOf(0f, 1f), "shared" to listOf(0f, 1f), "best" to listOf(1f, 0f), "other" to listOf(1f, 0f))
            coEvery { vectors.getVectorsByIds(any()) } returns stored
            val selector = RelatedChunkSelector("question", vectors, mapOf("related_chunk_number" to 2))
            assertEquals(listOf("best", "other"), selector.select(rows))
            coEvery { vectors.getVectorsByIds(any()) } returns stored - "best"
            assertEquals(listOf("shared", "first", "other"), selector.select(rows))
            assertEquals(listOf("first", "best", "other"), selector.select(rows, setOf("shared")))
            assertTrue(RelatedChunkSelector("question", vectors, mapOf("related_chunk_number" to 0)).select(rows).isEmpty())
        }

    @Test
    fun `mix includes vector only and graph only chunks without duplicates`() {
        runBlocking {
            val vectors = mockk<BaseVectorStorage>()
            coEvery { vectors.getVectorsByIds(any()) } returns emptyMap()
            val topK = 20
            coEvery { vectors.query("question", topK) } returns
                listOf(mapOf("id" to "vector", "content" to "vector only"), mapOf("id" to "graph", "content" to "graph only"))
            coEvery { entities.query("term", any()) } returns listOf(mapOf("entity_name" to "Entity"))
            coEvery { graph.getNodesBatch(listOf("Entity")) } returns mapOf("Entity" to mapOf("source_id" to "graph"))
            coEvery { textChunks.getById("graph") } returns mapOf("content" to "graph only")
            val params = QueryParam(mode = "mix", onlyNeedContext = true, llKeywords = listOf("term"), chunkTopK = topK)

            val result = assertNotNull(processor.kgQuery("question", params, chunksVdb = vectors))
            val chunks = result.rawData?.get("chunks") as List<*>
            assertEquals(listOf("vector", "graph"), chunks.map { (it as Map<*, *>)["id"] })
        }
    }

    @Test
    fun `hybrid retains ranked local and global relationships and their evidence`() {
        runBlocking {
            coEvery { entities.query("term", any()) } returns listOf(mapOf("entity_name" to "A"))
            coEvery { graph.getNodesBatch(listOf("A")) } returns mapOf("A" to emptyMap())
            val local = listOf("A" to "B", "A" to "C")
            coEvery { graph.getNodesEdgesBatch(listOf("A")) } returns mapOf("A" to local)
            coEvery { relations.query("theme", any()) } returns
                listOf(mapOf("src_id" to "Y", "tgt_id" to "X"), mapOf("src_id" to "B", "tgt_id" to "A"))
            coEvery { graph.getEdgesBatch(any()) } returns
                (local + listOf("Y" to "X", "B" to "A")).associateWith { (_, target) -> mapOf("source_id" to target) }
            coEvery { textChunks.getById(any()) } answers { mapOf("content" to firstArg<String>(), "file_path" to "doc.txt") }
            val params = QueryParam(mode = "hybrid", onlyNeedContext = true, llKeywords = listOf("term"), hlKeywords = listOf("theme"))
            val capped = assertNotNull(processor.kgQuery("question", params.copy(topK = 1, chunkTopK = 1)))
            assertEquals(3, (capped.rawData?.get("relations") as List<*>).size)
            assertEquals(1, (capped.rawData?.get("chunks") as List<*>).size)
            assertEquals("1", capped.referenceList.single()["reference_id"])
            val data = assertNotNull(processor.kgQuery("question", params)?.rawData)
            val edges = (data["relations"] as List<*>).map { it as Map<*, *> }
            assertEquals(listOf("A" to "B", "Y" to "X", "A" to "C"), edges.map { it["src_id"] to it["tgt_id"] })
            assertEquals(listOf("B", "X", "C"), (data["chunks"] as List<*>).map { (it as Map<*, *>)["id"] })

            val limited = assertNotNull(processor.kgQuery("question", params.copy(maxRelationTokens = 1))?.rawData)
            assertEquals(emptyList<Any>(), limited["relations"])
            assertEquals(emptyList<Any>(), limited["chunks"])
            val tiny = assertNotNull(processor.kgQuery("question", params.copy(maxTotalTokens = 1)))
            assertEquals("", tiny.content)
        }
    }

    @Test
    fun `single-level search uses available keywords when its preferred level is missing`() =
        runBlocking {
            processor.kgQuery("question", QueryParam(mode = "global", onlyNeedContext = true, llKeywords = listOf("name")))
            coVerify(exactly = 1) { entities.query("name", any()) }
            processor.kgQuery("question", QueryParam(mode = "local", onlyNeedContext = true, hlKeywords = listOf("topic")))
            coVerify(exactly = 1) { relations.query("topic", any()) }
            val longQuery = "q".repeat(50)
            val result = processor.kgQuery(longQuery, QueryParam(mode = "global", onlyNeedContext = true, hlKeywords = listOf(" ")))
            assertEquals("", result?.content)
            coVerify(exactly = 0) { entities.query(longQuery, any()) }
        }

    @Test
    fun `reusing query params does not retain generated fallback keywords`() {
        runBlocking {
            every { chat.supportedCapabilities() } returns emptySet()
            every { chat.chat(any<ChatRequest>()) } throws IllegalStateException("keyword service unavailable")
            every { chat.chat(any<List<ChatMessage>>()) } throws IllegalStateException("keyword service unavailable")
            val params = QueryParam(mode = "local", onlyNeedContext = true)

            processor.kgQuery("first", params)
            processor.kgQuery("second", params)

            coVerify(exactly = 1) { entities.query("first", any()) }
            coVerify(exactly = 1) { entities.query("second", any()) }
            assertTrue(params.llKeywords.isEmpty())
        }
    }
}
