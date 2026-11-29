package lightrag.operate

import dev.langchain4j.data.message.AiMessage
import dev.langchain4j.data.message.ChatMessage
import dev.langchain4j.data.message.SystemMessage
import dev.langchain4j.data.message.UserMessage
import dev.langchain4j.model.chat.StreamingChatModel
import dev.langchain4j.model.chat.response.ChatResponse
import dev.langchain4j.model.chat.response.StreamingChatResponseHandler
import kotlinx.coroutines.channels.Channel
import kotlinx.coroutines.flow.flow
import lightrag.core.QueryParam

internal fun QueryParam.userPromptSlot(config: Map<String, Any?>): String {
    val prefix = if (disableUserPromptPrefix) "" else (config["user_prompt_prefix"] as? String).orEmpty()
    val instructions = prefix + userPrompt.orEmpty()
    return if (instructions.isEmpty()) "n/a" else "\n\n$instructions"
}

internal fun promptPreview(
    system: String?,
    query: String,
): String = if (system.isNullOrEmpty()) query else "$system\n\n---User Query---\n\n$query"

internal fun QueryParam.finalMessages(
    system: String?,
    query: String,
): List<ChatMessage> =
    buildList {
        if (!system.isNullOrEmpty()) add(SystemMessage(system))
        for (turn in conversationHistory) {
            val content = turn["content"]?.takeIf { it.isNotBlank() } ?: continue
            when (turn["role"]) {
                "user" -> add(UserMessage(content))
                "assistant" -> add(AiMessage(content))
            }
        }
        add(UserMessage(query))
    }

internal fun streamMessages(
    streamingModel: StreamingChatModel,
    messages: List<ChatMessage>,
) = flow {
    val channel = Channel<String>(Channel.UNLIMITED)

    streamingModel.chat(
        messages,
        object : StreamingChatResponseHandler {
            override fun onPartialResponse(partialResponse: String) {
                channel.trySend(partialResponse)
            }

            override fun onCompleteResponse(response: ChatResponse) {
                channel.close()
            }

            override fun onError(error: Throwable) {
                channel.close(error)
            }
        },
    )

    for (token in channel) {
        emit(token)
    }
}
