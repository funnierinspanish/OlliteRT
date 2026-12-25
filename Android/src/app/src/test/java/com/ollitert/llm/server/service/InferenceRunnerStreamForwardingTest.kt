/*
 * Copyright 2025-2026 @NightMean (https://github.com/NightMean)
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

package com.ollitert.llm.server.service

import android.content.Context
import com.ollitert.llm.server.data.model.Model
import com.ollitert.llm.server.service.http.HttpResponse
import com.ollitert.llm.server.service.inference.InferenceRunner
import com.ollitert.llm.server.service.inference.InferenceRuntimeHealth
import com.ollitert.llm.server.service.inference.InferenceStreamingCoordinator
import io.mockk.every
import io.mockk.mockk
import io.mockk.verify
import kotlinx.serialization.json.Json
import org.junit.Before
import org.junit.Test
import java.util.concurrent.ExecutorService

/**
 * Regression test ensuring [InferenceRunner.streamInference] forwards per-turn
 * parameters (`thinkingBudgetTokens`, `frequencyPenalty`, `presencePenalty`,
 * `maxOutputToken`) verbatim to [InferenceStreamingCoordinator.streamInference].
 */
class InferenceRunnerStreamForwardingTest {

  private lateinit var coordinator: InferenceStreamingCoordinator
  private lateinit var runner: InferenceRunner
  private val json = Json { ignoreUnknownKeys = true }
  private val model = Model(name = "DeepSeek-R1-Distill-Qwen-1.5B")
  private val dummyResponse = HttpResponse.Sse {}

  @Before
  fun setUp() {
    coordinator = mockk(relaxed = true)
    every {
      coordinator.streamInference(
        model = any(),
        prompt = any(),
        requestId = any(),
        endpoint = any(),
        format = any(),
        timeoutSeconds = any(),
        images = any(),
        audioClips = any(),
        logId = any(),
        configSnapshot = any(),
        prefs = any(),
        schemaInjectionProviders = any(),
        schemaInjectionMessages = any(),
        suppressPerModelSystem = any(),
        enableThinkingOverride = any(),
        incrementalUserText = any(),
        conversationCacheGeneration = any(),
        prepareConversation = any(),
        onConversationFinished = any(),
        responseFormatSchema = any(),
        thinkingBudgetTokens = any(),
        frequencyPenalty = any(),
        presencePenalty = any(),
        maxOutputToken = any(),
      )
    } returns dummyResponse

    runner = InferenceRunner(
      context = mockk<Context>(relaxed = true),
      executor = mockk<ExecutorService>(relaxed = true),
      inferenceLock = Any(),
      logEvent = {},
      emitDebugStackTrace = { _, _, _ -> },
      buildSystemInstruction = { null },
      runtimeHealth = InferenceRuntimeHealth(),
      streamingCoordinator = coordinator,
    )
  }

  @Test
  fun streamChatLlmForwardsAllFourPerTurnParameters() {
    runner.streamChatLlm(
      model = model,
      prompt = "Explain local inference.",
      requestId = "r1",
      endpoint = "/v1/chat/completions",
      json = json,
      thinkingBudgetTokens = 256,
      frequencyPenalty = 0.5,
      presencePenalty = 0.75,
      maxOutputToken = 64,
    )

    verify(exactly = 1) {
      coordinator.streamInference(
        model = model,
        prompt = any(),
        requestId = "r1",
        endpoint = "/v1/chat/completions",
        format = any(),
        timeoutSeconds = any(),
        images = any(),
        audioClips = any(),
        logId = any(),
        configSnapshot = any(),
        prefs = any(),
        schemaInjectionProviders = any(),
        schemaInjectionMessages = any(),
        suppressPerModelSystem = any(),
        enableThinkingOverride = any(),
        incrementalUserText = any(),
        conversationCacheGeneration = any(),
        prepareConversation = any(),
        onConversationFinished = any(),
        responseFormatSchema = any(),
        thinkingBudgetTokens = 256,
        frequencyPenalty = 0.5,
        presencePenalty = 0.75,
        maxOutputToken = 64,
      )
    }
  }

  @Test
  fun streamMessagesLlmForwardsAllFourPerTurnParameters() {
    runner.streamMessagesLlm(
      model = model,
      prompt = "Explain local inference.",
      requestId = "r2",
      requestModelId = model.name,
      thinkingBudgetTokens = 256,
      frequencyPenalty = 0.5,
      presencePenalty = 0.75,
      maxOutputToken = 64,
    )

    verify(exactly = 1) {
      coordinator.streamInference(
        model = model,
        prompt = any(),
        requestId = "r2",
        endpoint = "/v1/messages",
        format = any(),
        timeoutSeconds = any(),
        images = any(),
        audioClips = any(),
        logId = any(),
        configSnapshot = any(),
        prefs = any(),
        schemaInjectionProviders = any(),
        schemaInjectionMessages = any(),
        suppressPerModelSystem = any(),
        enableThinkingOverride = any(),
        incrementalUserText = any(),
        conversationCacheGeneration = any(),
        prepareConversation = any(),
        onConversationFinished = any(),
        responseFormatSchema = any(),
        thinkingBudgetTokens = 256,
        frequencyPenalty = 0.5,
        presencePenalty = 0.75,
        maxOutputToken = 64,
      )
    }
  }

  @Test
  fun streamCompletionsForwardsMaxOutputToken() {
    runner.streamCompletions(
      model = model,
      prompt = "Complete this:",
      requestId = "r3",
      endpoint = "/v1/completions",
      json = json,
      maxOutputToken = 64,
    )

    verify(exactly = 1) {
      coordinator.streamInference(
        model = model,
        prompt = any(),
        requestId = "r3",
        endpoint = "/v1/completions",
        format = any(),
        timeoutSeconds = any(),
        images = any(),
        audioClips = any(),
        logId = any(),
        configSnapshot = any(),
        prefs = any(),
        schemaInjectionProviders = any(),
        schemaInjectionMessages = any(),
        suppressPerModelSystem = any(),
        enableThinkingOverride = any(),
        incrementalUserText = any(),
        conversationCacheGeneration = any(),
        prepareConversation = any(),
        onConversationFinished = any(),
        responseFormatSchema = any(),
        thinkingBudgetTokens = null,
        frequencyPenalty = null,
        presencePenalty = null,
        maxOutputToken = 64,
      )
    }
  }

  @Test
  fun streamLlmForwardsMaxOutputToken() {
    runner.streamLlm(
      model = model,
      prompt = "Respond concisely:",
      requestId = "r4",
      endpoint = "/v1/responses",
      json = json,
      maxOutputToken = 64,
    )

    verify(exactly = 1) {
      coordinator.streamInference(
        model = model,
        prompt = any(),
        requestId = "r4",
        endpoint = "/v1/responses",
        format = any(),
        timeoutSeconds = any(),
        images = any(),
        audioClips = any(),
        logId = any(),
        configSnapshot = any(),
        prefs = any(),
        schemaInjectionProviders = any(),
        schemaInjectionMessages = any(),
        suppressPerModelSystem = any(),
        enableThinkingOverride = any(),
        incrementalUserText = any(),
        conversationCacheGeneration = any(),
        prepareConversation = any(),
        onConversationFinished = any(),
        responseFormatSchema = any(),
        thinkingBudgetTokens = null,
        frequencyPenalty = null,
        presencePenalty = null,
        maxOutputToken = 64,
      )
    }
  }
}
