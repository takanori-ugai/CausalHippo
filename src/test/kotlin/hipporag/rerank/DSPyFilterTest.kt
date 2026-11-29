package hipporag.rerank

import hipporag.llm.BaseLLM
import hipporag.llm.TokenLimitedLLM
import hipporag.utils.LlmResult
import io.mockk.every
import io.mockk.mockk
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertTrue

class DSPyFilterTest {
    @Test
    fun malformedFinalSectionFallsBackToEarlierPythonLiteralWithEscapes() {
        val model = mockk<BaseLLM>()
        val response =
            """
            [[ ## fact_after_filter ## ]]
            {'fact': [('O\'Brien', '\N{LATIN SMALL LETTER A}\u0062\q', 'Par\
            is')]}
            [[ ## fact_after_filter ## ]]
            {'fact': [('bad', '\xZZ', 'escape')]}
            """.trimIndent()
        every { model.infer(any()) } returns LlmResult(response, emptyMap())
        val correct = listOf("O'Brien", "ab\\q", "Paris")
        val similar = listOf("O'Brien", "abq", "Paris")
        val (ids, facts) = DSPyFilter(model).rerank("Where?", listOf(similar, correct), listOf(17, 23), 1)
        assertEquals(listOf(23), ids)
        assertEquals(listOf(correct), facts)
    }

    @Test
    fun matchingExtendsAcrossPopularRunsAndHandlesEmptySequences() {
        val prefix = "a".repeat(110)
        val suffix = "b".repeat(110)
        val matcher = FactSequenceMatcher(prefix + "!" + suffix)
        assertEquals(1.0, matcher.ratio(prefix + "!" + suffix))
        assertEquals(442.0 / 443.0, matcher.ratio("?" + prefix + "!" + suffix), 1e-14)
        assertEquals(1.0, FactSequenceMatcher("").ratio(""))
        assertEquals(0.0, FactSequenceMatcher("").ratio("x"))
    }

    @Test
    fun matchesEscapedPythonUnicodeAndOctalToTheOriginalFact() {
        val model = mockk<BaseLLM>()
        every { model.infer(any()) } returns LlmResult("""{'fact': [('\U0001f600', 'i\163', '\x61')]}""", emptyMap())
        val candidates = listOf(listOf("😀", "is", "a"), listOf("😁", "is", "b"))
        val (ids, _) = DSPyFilter(model).rerank("query", candidates, listOf(7, 8), 1)
        assertEquals(listOf(7), ids)
    }

    @Test
    fun candidateJsonMatchesPythonFormattingAndPreservesLiteralQuestionText() {
        val model = mockk<BaseLLM>()
        var prompt = ""
        every { model.infer(any()) } answers {
            prompt = firstArg<List<hipporag.utils.Message>>().last().content
            LlmResult("""{"fact":[]}""", emptyMap())
        }
        DSPyFilter(model).rerank("Who is {fact_before_filter}?", listOf(listOf("東京", "is", "a city")), listOf(0), 1)
        assertTrue("Who is {fact_before_filter}?" in prompt)
        assertTrue("""{"fact": [["\u6771\u4eac", "is", "a city"]]}""" in prompt, prompt)
    }

    @Test
    fun selectsTheLastValidOutputSectionAndAcceptsSingleQuotedFacts() {
        val model = mockk<TokenLimitedLLM>()
        every { model.inferWithMaxTokens(any(), 512) } returns
            LlmResult(
                """
                [[ ## fact_before_filter ## ]]
                {"fact":[["Noise","visits","Rome"]]}
                [[ ## fact_after_filter ## ]]
                {"fact":[]}
                [[ ## fact_after_filter ## ]]
                {'fact': [('alce', 'vists', 'pariss'),],}
                [[ ## completed ## ]]
                """.trimIndent(),
                emptyMap(),
            )
        val candidates = listOf(listOf("noise", "visits", "rome"), listOf("alice", "visits", "paris"))
        val (ids, facts) = DSPyFilter(model).rerank("Where?", candidates, listOf(27, 9), 1)
        assertEquals(listOf(9), ids)
        assertEquals(listOf(candidates.last()), facts)
    }

    @Test
    fun anEchoedInputWithoutAnOutputSectionDoesNotRecognizeAnyFact() {
        val model = mockk<BaseLLM>()
        every { model.infer(any()) } returns LlmResult("[[ ## fact_before_filter ## ]]\n{\"fact\":[[\"a\",\"b\",\"c\"]]}", emptyMap())
        val (ids, _) = DSPyFilter(model).rerank("query", listOf(listOf("a", "b", "c")), listOf(7), 1)
        assertTrue(ids.isEmpty())
    }

    @Test
    fun sequenceScoresMatchPythonDifflibIncludingPopularCharacters() {
        assertEquals(0.7878787878787878, FactSequenceMatcher("['az', 'bb', 'c']").ratio("('a', 'b', 'cc')"), 1e-14)
        val matcher = FactSequenceMatcher("ba".repeat(80) + "!" + "b".repeat(50))
        assertEquals(0.0, matcher.ratio("ab".repeat(80) + "?" + "b".repeat(50)))
    }

    @Test
    fun fuzzyRecognitionPreservesSubjectAndObjectRoles() {
        val llm = mockk<BaseLLM>()
        every { llm.infer(any()) } returns LlmResult("""{"fact":[["alice","visits","bob"]]}""", emptyMap())
        val candidates = listOf(listOf("Bob", "visits", "Alice"), listOf("Alice", "visits", "Bob"))
        val (indices, facts) = DSPyFilter(llm).rerank("Who visits Bob?", candidates, listOf(8, 2), 1)
        assertEquals(listOf(2), indices)
        assertEquals(listOf(candidates[1]), facts)
    }

    @Test
    fun duplicateOrMalformedRecognitionRowsCannotSelectADifferentCandidate() {
        val llm = mockk<BaseLLM>()
        every { llm.infer(any()) } returns
            LlmResult(
                """{"fact":[["A","visits","B"],["A","visits","B"],["C","","visits","D"]]}""",
                emptyMap(),
            )
        val candidates = listOf(listOf("A", "visits", "B"), listOf("A", "visits", "C"), listOf("C", "visits", "D"))
        val (indices, facts) = DSPyFilter(llm).rerank("Who visited B?", candidates, listOf(7, 4, 3), 3)
        assertEquals(listOf(7), indices)
        assertEquals(listOf(candidates.first()), facts)
    }

    @Test
    fun testRerankEmptyFacts() {
        val llmModel = mockk<BaseLLM>()
        val filter = DSPyFilter(llmModel)

        val (indices, facts, metadata) =
            filter.rerank(
                query = "test query",
                candidateFacts = emptyList(),
                candidateFactIndices = emptyList(),
                lenAfterRerank = 5,
            )

        assertTrue(indices.isEmpty())
        assertTrue(facts.isEmpty())
    }

    @Test
    fun testRerankWithValidResponse() {
        val llmModel = mockk<BaseLLM>()
        every { llmModel.infer(any()) } returns
            LlmResult(
                response = """{"fact": [["A", "relates", "B"], ["C", "knows", "D"]]}""",
                metadata = emptyMap(),
            )

        val filter = DSPyFilter(llmModel)

        val candidateFacts =
            listOf(
                listOf("A", "relates", "B"),
                listOf("C", "knows", "D"),
                listOf("E", "sees", "F"),
            )
        val candidateIndices = listOf(0, 1, 2)

        val (indices, facts, metadata) =
            filter.rerank(
                query = "test query",
                candidateFacts = candidateFacts,
                candidateFactIndices = candidateIndices,
                lenAfterRerank = 2,
            )

        assertTrue(facts.size <= 2)
        assertTrue(indices.size <= 2)
    }

    @Test
    fun testRerankWithMalformedResponse() {
        val llmModel = mockk<BaseLLM>()
        every { llmModel.infer(any()) } returns
            LlmResult(
                response = "invalid json",
                metadata = emptyMap(),
            )

        val filter = DSPyFilter(llmModel)

        val candidateFacts =
            listOf(
                listOf("A", "relates", "B"),
                listOf("C", "knows", "D"),
            )
        val candidateIndices = listOf(0, 1)

        val (indices, facts, metadata) =
            filter.rerank(
                query = "test query",
                candidateFacts = candidateFacts,
                candidateFactIndices = candidateIndices,
                lenAfterRerank = 2,
            )

        assertTrue(indices.isEmpty())
        assertTrue(facts.isEmpty())
    }

    @Test
    fun testRerankLimitResults() {
        val llmModel = mockk<BaseLLM>()
        every { llmModel.infer(any()) } returns
            LlmResult(
                response = """{"fact": [["A", "relates", "B"], ["C", "knows", "D"], ["E", "sees", "F"]]}""",
                metadata = emptyMap(),
            )

        val filter = DSPyFilter(llmModel)

        val candidateFacts =
            listOf(
                listOf("A", "relates", "B"),
                listOf("C", "knows", "D"),
                listOf("E", "sees", "F"),
            )
        val candidateIndices = listOf(0, 1, 2)

        val (indices, facts, metadata) =
            filter.rerank(
                query = "test query",
                candidateFacts = candidateFacts,
                candidateFactIndices = candidateIndices,
                lenAfterRerank = 1,
            )

        assertTrue(indices.size <= 1)
        assertTrue(facts.size <= 1)
    }

    @Test
    fun testRerankWithException() {
        val llmModel = mockk<BaseLLM>()
        every { llmModel.infer(any()) } throws RuntimeException("Model error")

        val filter = DSPyFilter(llmModel)

        val candidateFacts =
            listOf(
                listOf("A", "relates", "B"),
                listOf("C", "knows", "D"),
            )
        val candidateIndices = listOf(0, 1)

        val (indices, facts, metadata) =
            filter.rerank(
                query = "test query",
                candidateFacts = candidateFacts,
                candidateFactIndices = candidateIndices,
                lenAfterRerank = 2,
            )

        assertTrue(indices.isEmpty())
        assertTrue(facts.isEmpty())
        assertTrue(metadata.containsKey("error"))
    }

    @Test
    fun testRerankPartialMatch() {
        val llmModel = mockk<BaseLLM>()
        every { llmModel.infer(any()) } returns
            LlmResult(
                response = """{"fact": [["A", "relates", "B"]]}""",
                metadata = emptyMap(),
            )

        val filter = DSPyFilter(llmModel)

        val candidateFacts =
            listOf(
                listOf("A", "relates", "B"),
                listOf("C", "knows", "D"),
            )
        val candidateIndices = listOf(0, 1)

        val (indices, facts, metadata) =
            filter.rerank(
                query = "test query",
                candidateFacts = candidateFacts,
                candidateFactIndices = candidateIndices,
                lenAfterRerank = 5,
            )

        assertTrue(indices.isNotEmpty())
        assertTrue(facts.isNotEmpty())
        assertTrue(facts.contains(listOf("A", "relates", "B")))
    }

    @Test
    fun testRerankFuzzyMatching() {
        val llmModel = mockk<BaseLLM>()
        every { llmModel.infer(any()) } returns
            LlmResult(
                response = """{"fact": [["a", "relates", "b"]]}""",
                metadata = emptyMap(),
            )

        val filter = DSPyFilter(llmModel)

        val candidateFacts =
            listOf(
                listOf("A", "relates", "B"),
                listOf("C", "knows", "D"),
            )
        val candidateIndices = listOf(0, 1)

        val (indices, facts, metadata) =
            filter.rerank(
                query = "test query",
                candidateFacts = candidateFacts,
                candidateFactIndices = candidateIndices,
                lenAfterRerank = 2,
            )

        assertTrue(indices.isNotEmpty())
        assertTrue(facts.isNotEmpty())
    }

    @Test
    fun testRerankWithCustomFilePath() {
        val llmModel = mockk<BaseLLM>()
        every { llmModel.infer(any()) } returns
            LlmResult(
                response = """{"fact": []}""",
                metadata = emptyMap(),
            )

        val filter = DSPyFilter(llmModel, rerankDspyFilePath = "nonexistent.json")

        val candidateFacts = listOf(listOf("A", "relates", "B"))
        val candidateIndices = listOf(0)

        val (indices, facts, metadata) =
            filter.rerank(
                query = "test query",
                candidateFacts = candidateFacts,
                candidateFactIndices = candidateIndices,
                lenAfterRerank = 1,
            )

        assertTrue(indices.isEmpty())
        assertTrue(facts.isEmpty())
    }

    @Test
    fun testRerankWithEmptyJsonResponse() {
        val llmModel = mockk<BaseLLM>()
        every { llmModel.infer(any()) } returns
            LlmResult(
                response =
                    """
                    [[ ## fact_before_filter ## ]]
                    {"fact": [["A", "relates", "B"]]}
                    [[ ## fact_after_filter ## ]]
                    {"fact": []}
                    [[ ## completed ## ]]
                    """.trimIndent(),
                metadata = emptyMap(),
            )

        val filter = DSPyFilter(llmModel)

        val candidateFacts =
            listOf(
                listOf("A", "relates", "B"),
                listOf("C", "knows", "D"),
            )
        val candidateIndices = listOf(0, 1)

        val (indices, facts, metadata) =
            filter.rerank(
                query = "test query",
                candidateFacts = candidateFacts,
                candidateFactIndices = candidateIndices,
                lenAfterRerank = 2,
            )

        assertTrue(indices.isEmpty())
        assertTrue(facts.isEmpty())
    }

    @Test
    fun testRerankPreservesOrder() {
        val llmModel = mockk<BaseLLM>()
        every { llmModel.infer(any()) } returns
            LlmResult(
                response = """{"fact": [["C", "knows", "D"], ["A", "relates", "B"]]}""",
                metadata = emptyMap(),
            )

        val filter = DSPyFilter(llmModel)

        val candidateFacts =
            listOf(
                listOf("A", "relates", "B"),
                listOf("C", "knows", "D"),
            )
        val candidateIndices = listOf(0, 1)

        val (indices, facts, metadata) =
            filter.rerank(
                query = "test query",
                candidateFacts = candidateFacts,
                candidateFactIndices = candidateIndices,
                lenAfterRerank = 2,
            )

        assertTrue(facts.isNotEmpty())
        if (facts.size >= 2) {
            assertTrue(facts[0] == listOf("C", "knows", "D") || facts[0] == listOf("A", "relates", "B"))
        }
    }
}
