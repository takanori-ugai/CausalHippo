package hipporag.llm

import hipporag.utils.LlmResult
import hipporag.utils.Message

/**
 * Abstraction for chat-oriented language models.
 */
interface BaseLLM {
    /**
     * Performs inference for the given [messages].
     */
    fun infer(messages: List<Message>): LlmResult
}

/** A chat provider that supports an output budget on a single request. */
interface TokenLimitedLLM : BaseLLM {
    fun inferWithMaxTokens(
        messages: List<Message>,
        maxTokens: Int,
    ): LlmResult
}
