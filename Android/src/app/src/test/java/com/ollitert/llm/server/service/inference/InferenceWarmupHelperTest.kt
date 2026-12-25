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

package com.ollitert.llm.server.service.inference

import android.content.Context
import com.ollitert.llm.server.data.model.Model
import com.ollitert.llm.server.data.prefs.WARMUP_MAX_OUTPUT_TOKENS
import com.ollitert.llm.server.data.prefs.WARMUP_MESSAGE
import io.mockk.mockk
import org.junit.Assert.assertEquals
import org.junit.Test

class InferenceWarmupHelperTest {

  @Test
  fun warmUpModelCapsOutputToOneToken() {
    val context = mockk<Context>(relaxed = true)
    val model = Model(name = "DeepSeek-R1-Distill-Qwen-1.5B")
    var capturedPrompt: String? = null
    var capturedMaxOutputToken: Int? = null

    InferenceWarmupHelper.warmUpModel(context, model) { _, prompt, _, _, _, _, maxOutputToken ->
      capturedPrompt = prompt
      capturedMaxOutputToken = maxOutputToken
      "Hi" to null
    }

    assertEquals(WARMUP_MESSAGE, capturedPrompt)
    assertEquals(1, WARMUP_MAX_OUTPUT_TOKENS)
    assertEquals(1, capturedMaxOutputToken)
  }

  @Test(expected = RuntimeException::class)
  fun warmUpModelPropagatesModelInitFailure() {
    val context = mockk<Context>(relaxed = true)
    val model = Model(name = "DeepSeek-R1-Distill-Qwen-1.5B")

    InferenceWarmupHelper.warmUpModel(context, model) { _, _, _, _, _, _, _ ->
      null to "model_init_failed: out of memory"
    }
  }
}
