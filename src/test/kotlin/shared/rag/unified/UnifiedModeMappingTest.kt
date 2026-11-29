package shared.rag.unified

import causalhippo.CausalHippoQueryParam
import causalhippo.CausalHippoRAG
import causalrag.CausalRAG
import causalrag.CausalRagRunResult
import com.microsoft.graphrag.GraphRAG
import hipporag.HippoRAG
import hipporag.utils.QuerySolution
import io.mockk.coEvery
import io.mockk.coVerify
import io.mockk.every
import io.mockk.mockk
import kotlinx.coroutines.runBlocking
import lightrag.core.LightRAG
import pathrag.PathRAG
import kotlin.test.Test
import kotlin.test.assertEquals
import com.microsoft.graphrag.QueryParam as GraphQueryParam
import com.microsoft.graphrag.query.QueryResult as GraphQueryResult
import hipporag.QueryParam as HippoQueryParam
import lightrag.core.QueryParam as LightQueryParam
import lightrag.core.QueryResult as LightQueryResult
import pathrag.base.QueryParam as PathQueryParam

class UnifiedModeMappingTest {
    @Test
    fun `light adapter exposes native mix retrieval`() =
        runBlocking {
            val delegate = mockk<LightRAG>()
            coEvery { delegate.aquery(any(), any()) } returns LightQueryResult(content = "ok")
            val result = LightRagUnifiedAdapter(delegate).aquery("q", UnifiedQuery(mode = UnifiedMode.MIX))
            assertEquals("mix", result.metadata["modeUsed"])
            coVerify { delegate.aquery("q", match { it.mode == "mix" }) }
        }

    @Test
    fun `graph adapter maps LOCAL to local`() =
        runBlocking {
            val delegate = mockk<GraphRAG>()
            coEvery { delegate.aquery(any(), any()) } returns GraphQueryResult(answer = "ok", context = emptyList())

            val adapter = GraphRagUnifiedAdapter(delegate)
            adapter.aquery("q", UnifiedQuery(mode = UnifiedMode.LOCAL))

            coVerify(exactly = 1) {
                delegate.aquery(
                    "q",
                    withArg<GraphQueryParam> { param ->
                        assertEquals("local", param.mode)
                    },
                )
            }
        }

    @Test
    fun `light adapter maps NAIVE to naive`() =
        runBlocking {
            val delegate = mockk<LightRAG>()
            coEvery { delegate.aquery(any(), any()) } returns LightQueryResult(content = "ok")

            val adapter = LightRagUnifiedAdapter(delegate)
            adapter.aquery("q", UnifiedQuery(mode = UnifiedMode.NAIVE))

            coVerify(exactly = 1) {
                delegate.aquery(
                    "q",
                    withArg<LightQueryParam> { param ->
                        assertEquals("naive", param.mode)
                    },
                )
            }
        }

    @Test
    fun `path adapter maps GLOBAL to global`() =
        runBlocking {
            val delegate = mockk<PathRAG>()
            coEvery { delegate.aquery(any(), any()) } returns "ctx"

            val adapter = PathRagUnifiedAdapter(delegate)
            adapter.aquery(
                "q",
                UnifiedQuery(
                    mode = UnifiedMode.GLOBAL,
                    maxContextTokens = 80,
                    includeAnswer = false,
                    includeContext = true,
                ),
            )

            coVerify(exactly = 1) {
                delegate.aquery(
                    "q",
                    withArg<PathQueryParam> { param ->
                        assertEquals("global", param.mode)
                        assertEquals(80, param.maxContextTokens)
                    },
                )
            }
        }

    @Test
    fun `path adapter generates from the context it returns`() =
        runBlocking {
            val delegate = mockk<PathRAG>()
            coEvery { delegate.aquery("q", any()) } returns "retrieved evidence"
            coEvery { delegate.answerFromContext("q", any(), "retrieved evidence") } returns "answer"
            val result = PathRagUnifiedAdapter(delegate).aquery("q", UnifiedQuery(includeAnswer = true, includeContext = true))
            assertEquals("answer", result.answer)
            assertEquals("retrieved evidence", result.context.single().text)
            coVerify(exactly = 1) { delegate.aquery("q", any()) }
        }

    @Test
    fun `hippo adapter maps DPR to dpr`() =
        runBlocking {
            val delegate = mockk<HippoRAG>()
            val passage = "  Title\nBody\n"
            coEvery { delegate.aquery(any(), any()) } returns
                QuerySolution("q", listOf(passage, "unused"), doubleArrayOf(0.8, 0.3), answer = "ok", answerContext = listOf(passage))

            val adapter = HippoRagUnifiedAdapter(delegate)
            val response = adapter.aquery("q", UnifiedQuery(mode = UnifiedMode.DPR))
            assertEquals(listOf(ContextItem(id = "0", text = passage, score = 0.8)), response.context)
            assertEquals(listOf(ReferenceItem(id = "0", snippet = passage)), response.references)

            coVerify(exactly = 1) {
                delegate.aquery(
                    "q",
                    withArg<HippoQueryParam> { param ->
                        assertEquals("dpr", param.mode)
                    },
                )
            }
        }

    @Test
    fun `causal adapter maps maxPaths extra`() =
        runBlocking {
            val delegate = mockk<CausalRAG>()
            coEvery { delegate.aquery(any(), any()) } returns
                CausalRagRunResult(answer = "ok", context = emptyList(), causalPaths = emptyList())

            val adapter = CausalRagUnifiedAdapter(delegate)
            adapter.aquery(
                "q",
                UnifiedQuery(
                    mode = UnifiedMode.CAUSAL,
                    extras = mapOf("maxPaths" to 7),
                ),
            )

            coVerify(exactly = 1) {
                delegate.aquery(
                    "q",
                    withArg<causalrag.QueryParam> { param ->
                        assertEquals(7, param.maxPaths)
                    },
                )
            }
        }

    @Test
    fun `causal references-only and metadata-only requests agree across entry points`() =
        runBlocking {
            val delegate = mockk<CausalRAG>()
            val adapter = CausalRagUnifiedAdapter(delegate)
            val question = "  なぜ？\nWhy café?  "
            val request = UnifiedQuery(text = "legacy text", includeAnswer = false, includeContext = false, includeReferences = true)
            val params = causalrag.QueryParam(onlyNeedContext = true)
            coEvery { delegate.aquery(question, params) } returns CausalRagRunResult("", listOf("source"), emptyList())
            val references = adapter.query(question, request)
            assertEquals(references, adapter.aquery(question, request))
            assertEquals(listOf("source"), references.references.map { it.snippet })
            assertEquals(emptyList(), references.context)
            val metadata = request.copy(includeReferences = false)
            assertEquals(adapter.query(question, metadata), adapter.aquery(question, metadata))
            coVerify(exactly = 2) { delegate.aquery(any(), any()) }
        }

    @Test
    fun `causal hippo routes references paths and metadata consistently for the original question`() =
        runBlocking {
            val delegate = mockk<CausalHippoRAG>()
            val adapter = CausalHippoRagUnifiedAdapter(delegate)
            val question = "  なぜ洪水？\nWhy café?  "
            val request = UnifiedQuery(text = "legacy text", includeAnswer = false, includeContext = false, includeReferences = true)
            val paths = listOf(listOf("rain", "flood"))
            for (includePaths in listOf(false, true)) {
                val params = CausalHippoQueryParam(onlyNeedContext = true, onlyNeedCausalPaths = includePaths)
                coEvery { delegate.aquery(question, params) } returns CausalRagRunResult("", listOf("source"), paths)
                val options = request.copy(includeGraphPaths = includePaths)
                val result = adapter.aquery(question, options)
                assertEquals(listOf("source"), result.references.map { it.snippet })
                assertEquals(emptyList(), result.context)
                assertEquals(if (includePaths) paths else emptyList(), result.graphPaths)
                assertEquals(result, adapter.query(question, options))
            }
            val metadataOnly = request.copy(includeReferences = false)
            assertEquals(adapter.aquery(question, metadataOnly), adapter.query(question, metadataOnly))
            coVerify(exactly = 4) { delegate.aquery(any(), any()) }
        }

    @Test
    fun `causal hippo adapter maps maxPaths extra`() =
        runBlocking {
            val delegate = mockk<CausalHippoRAG>()
            coEvery { delegate.aquery(any(), any()) } returns
                CausalRagRunResult(answer = "ok", context = emptyList(), causalPaths = emptyList())

            val adapter = CausalHippoRagUnifiedAdapter(delegate)
            adapter.aquery(
                "q",
                UnifiedQuery(
                    mode = UnifiedMode.CAUSAL,
                    extras = mapOf("maxPaths" to 9),
                ),
            )

            coVerify(exactly = 1) {
                delegate.aquery(
                    "q",
                    withArg<CausalHippoQueryParam> { param ->
                        assertEquals(9, param.maxPaths)
                    },
                )
            }
        }
}
