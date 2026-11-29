// Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
//
// Redistribution and use in source and binary forms, with or without
// modification, are permitted provided that the following conditions
// are met:
//  * Redistributions of source code must retain the above copyright
//    notice, this list of conditions and the following disclaimer.
//  * Redistributions in binary form must reproduce the above copyright
//    notice, this list of conditions and the following disclaimer in the
//    documentation and/or other materials provided with the distribution.
//  * Neither the name of NVIDIA CORPORATION nor the names of its
//    contributors may be used to endorse or promote products derived
//    from this software without specific prior written permission.
//
// THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS ``AS IS'' AND ANY
// EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
// IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR
// PURPOSE ARE DISCLAIMED.  IN NO EVENT SHALL THE COPYRIGHT OWNER OR
// CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL,
// EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO,
// PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR
// PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY
// OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
// (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
// OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

package triton.client;

import static org.junit.Assert.assertArrayEquals;
import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertNotNull;
import static org.junit.Assert.assertNull;

import com.sun.net.httpserver.Headers;
import com.sun.net.httpserver.HttpServer;
import java.net.InetSocketAddress;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.Collections;
import java.util.List;
import org.apache.commons.io.IOUtils;
import org.junit.Test;
import triton.client.pojo.DataType;
import triton.client.pojo.IOTensor;
import triton.client.pojo.Parameters;

public class InferInputTest {
  private static void assertBinary(InferInput input)
  {
    IOTensor tensor = input.getTensor();
    assertNull(tensor.getData());
    assertEquals(
        Integer.valueOf(input.getBinaryData().length),
        tensor.getParameters().getInt(Parameters.KEY_BINARY_DATA_SIZE));
  }

  private static void assertJSON(InferInput input, Object expected)
  {
    IOTensor tensor = input.getTensor();
    assertArrayEquals(new Object[] {expected}, tensor.getData());
    assertNull(input.getBinaryData());
    assertNull(tensor.getParameters().getInt(Parameters.KEY_BINARY_DATA_SIZE));
  }

  @Test public void switchSignedInputEncoding()
  {
    InferInput input = new InferInput("X", new long[] {1}, DataType.INT32);
    input.setData(new int[] {1}, false);
    input.setData(new int[] {2}, true);
    assertBinary(input);
    input.setData(new int[] {3}, false);
    assertJSON(input, 3);
  }

  @Test public void switchUnsignedInputEncoding()
  {
    InferInput input = new InferInput("X", new long[] {1}, DataType.UINT8);
    input.setData(new byte[] {1}, true);
    input.setData(new byte[] {2}, false);
    assertJSON(input, 2L);
    input.setData(new byte[] {3}, true);
    assertBinary(input);
  }

  @Test public void reuseArgumentsAcrossEncodings() throws Exception
  {
    HttpServer server =
        HttpServer.create(new InetSocketAddress("127.0.0.1", 0), 0);
    List<Headers> headers = Collections.synchronizedList(new ArrayList<>());
    server.createContext("/v2/models/echo/infer", exchange -> {
      IOUtils.toByteArray(exchange.getRequestBody());
      headers.add(exchange.getRequestHeaders());
      byte[] response = "{\"outputs\":[]}".getBytes(StandardCharsets.UTF_8);
      exchange.sendResponseHeaders(200, response.length);
      exchange.getResponseBody().write(response);
      exchange.close();
    });
    server.start();
    try (
        InferenceServerClient client = new InferenceServerClient(
            "127.0.0.1:" + server.getAddress().getPort(), 3000, 3000)) {
      client.setRetryCnt(0);
      InferInput input = new InferInput("X", new long[] {1}, DataType.INT32);
      InferenceServerClient.InferArguments args =
          new InferenceServerClient.InferArguments("echo", input)
              .setHeader("X-Caller", "test");
      input.setData(new int[] {1}, true);
      client.infer(args);
      input.setData(new int[] {2}, false);
      client.infer(args);
    }
    finally {
      server.stop(0);
    }
    assertEquals(2, headers.size());
    assertNotNull(headers.get(0).getFirst("Inference-Header-Content-Length"));
    assertNull(headers.get(1).getFirst("Inference-Header-Content-Length"));
    assertEquals("test", headers.get(0).getFirst("X-Caller"));
    assertEquals("test", headers.get(1).getFirst("X-Caller"));
  }

  @Test public void switchStringInputEncoding()
  {
    InferInput input = new InferInput("X", new long[] {1}, DataType.BYTES);
    input.setData(new String[] {"first"}, true);
    input.setData(new String[] {"second"}, false);
    assertJSON(input, "second");
    input.setData(new String[] {"third"}, true);
    assertBinary(input);
  }
}
