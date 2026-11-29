package causalrag.causalgraph.builder

import causalrag.generator.llm.LLMInterface
import causalrag.utils.SimpleHashEmbedding
import com.sun.net.httpserver.HttpServer
import io.mockk.every
import io.mockk.mockk
import org.junit.Test
import tools.jackson.module.kotlin.jacksonObjectMapper
import java.net.InetSocketAddress
import java.util.concurrent.atomic.AtomicReference
import kotlin.test.assertEquals
import kotlin.test.assertTrue

class IndexingReportTest {
    @Test
    fun `extracts supported response envelopes and reports unrecognized objects`() {
        val llm = mockk<LLMInterface>()
        val payload = """{"CAUSE":"rain","EFFECT":"flood","Confidence":0.91}"""
        val builder =
            CausalGraphBuilder(normalizeNodes = false, extractorMethod = "llm", llmInterface = llm, embeddingModel = SimpleHashEmbedding())
        for (response in listOf("""{"data":[$payload]}""", """{"results":[$payload]}""", "Model output: [$payload]")) {
            builder.clear()
            every { llm.generate(any(), 0.1, 800, false, true, true) } returns response
            builder.indexDocuments(listOf("Rain causes floods downstream."))
            assertEquals(0, builder.lastIndexingReport.failedChunkCount)
            assertEquals(0.91, builder.getGraph().edgeWeight("rain", "flood"))
        }
        every { llm.generate(any(), 0.1, 800, false, true, true) } returns """{"cause":"rain","metadata":[]}"""
        val passage = "This document must be eligible for retry."
        builder.indexDocuments(listOf(passage))
        assertEquals(1, builder.lastIndexingReport.failedChunkCount)
        assertTrue(!builder.hasCompletedPassage(passage))
        assertEquals(0.91, builder.getGraph().edgeWeight("rain", "flood"))
    }

    @Test
    fun `hybrid extraction retains the predicate for a rule match`() {
        val llm = mockk<LLMInterface>()
        every { llm.generate(any(), 0.1, 800, false, true, true) } returns
            """[{"cause":"smoking","relation":"causes","effect":"lung cancer"}]"""
        val result = CausalTripleExtractor("hybrid", llm).extract("smoking causes lung cancer.")
        assertEquals("causes", result.single().relation)
    }

    @Test
    fun `distinct label pairs containing separators survive deduplication`() {
        val llm = mockk<LLMInterface>()
        every { llm.generate(any(), 0.1, 800, false, true, true) } returns
            """[{'cause':'aaa|bbb','effect':'ccc'}, {'cause':'aaa','effect':'bbb|ccc'}]"""
        val extractor = CausalTripleExtractor("hybrid", llm)
        assertEquals(
            listOf(CausalTriple("aaa|bbb", "ccc", 0.7), CausalTriple("aaa", "bbb|ccc", 0.7)),
            extractor.extract("A document without a rule match."),
        )
    }

    @Test
    fun `graph extraction sends the reference temperature and completion budget`() {
        val requestBody = AtomicReference<String>()
        val server = HttpServer.create(InetSocketAddress("127.0.0.1", 0), 0)
        server.createContext("/v1/chat/completions") { exchange ->
            requestBody.set(exchange.requestBody.bufferedReader().use { it.readText() })
            val response =
                """{"id":"test","created":1,"object":"chat.completion","model":"gpt-4o-mini",
                    "choices":[{"index":0,"message":{"role":"assistant","content":"[]"},"finish_reason":"stop"}]}""".toByteArray()
            exchange.responseHeaders.set("Content-Type", "application/json")
            exchange.sendResponseHeaders(200, response.size.toLong())
            exchange.responseBody.use { it.write(response) }
        }
        server.start()
        try {
            val llm = LLMInterface(apiKey = "test", baseUrl = "http://127.0.0.1:${server.address.port}/v1")
            val builder = CausalGraphBuilder(extractorMethod = "llm", llmInterface = llm, embeddingModel = SimpleHashEmbedding())
            builder.indexDocuments(listOf("A document without an explicit causal relation."))
            assertEquals(0, builder.lastIndexingReport.failedChunkCount)
            val body = jacksonObjectMapper().readTree(requestBody.get())
            assertEquals(0.1, body["temperature"].asDouble())
            assertEquals(800, body["max_completion_tokens"].asInt())
        } finally {
            server.stop(0)
        }
    }

    @Test
    fun `structured LLM responses create only supported directed edges`() {
        val llm = mockk<LLMInterface>()
        every { llm.generate(any(), 0.1, 800, false, true, true) } returnsMany
            listOf(
                """{"metadata":[1],"triples":[{"cause":null,"source":"rainfall","effect":"flooding","score":0.9},{"cause":null,"effect":"bogus"},{"cause":" ","effect":"bogus"},{"cause":"降雨","effect":"洪水","confidence":0.9},{"cause":"drought","effect":"losses","confidence":0.2}]}""",
                """{"cause":"flooding","effect":"erosion","confidence":"NaN","weight":0.8}""",
            )
        val builder =
            CausalGraphBuilder(normalizeNodes = false, extractorMethod = "llm", llmInterface = llm, embeddingModel = SimpleHashEmbedding())
        builder.indexDocuments(listOf("First source document.", "Second source document."))
        val graph = builder.getGraph()
        assertEquals(0, builder.lastIndexingReport.failedChunkCount)
        assertEquals(3, graph.numberOfEdges())
        assertEquals(0.9, graph.edgeWeight("降雨", "洪水"))
        assertEquals(0.9, graph.edgeWeight("rainfall", "flooding"))
        assertEquals(0.8, graph.edgeWeight("flooding", "erosion"))
    }

    @Test
    fun `rules retain Unicode node labels and passive causal direction`() {
        val extractor = CausalTripleExtractor("rule")
        assertEquals(listOf(CausalTriple("sécheresse", "érosion", 0.8)), extractor.extract("érosion is caused by sécheresse."))
    }

    @Test
    fun `indexing reports extraction failures while retaining successful triples`() {
        val llm = mockk<LLMInterface>()
        every { llm.generate(any(), 0.1, 800, false, true, true) } returnsMany
            listOf("malformed", """[{"cause":"heavy rain","effect":"flooding","confidence":0.9}]""", "[]")
        val builder =
            CausalGraphBuilder(extractorMethod = "llm", llmInterface = llm, embeddingModel = SimpleHashEmbedding())

        val edges = builder.indexDocuments(listOf("Extraction fails for this document.", "Heavy rain causes flooding."))
        assertEquals(1, edges)
        assertEquals(1, builder.lastIndexingReport.failedChunkCount)
        val failure = builder.lastIndexingReport.failures.single()
        assertEquals("0:0", failure.chunk)
        assertTrue(failure.reason.contains("JSON"))

        builder.indexDocuments(listOf("A valid response may contain no relationships."))
        assertEquals(0, builder.lastIndexingReport.failedChunkCount)
    }
}
