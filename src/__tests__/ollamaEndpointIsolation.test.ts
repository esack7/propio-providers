import { createServer } from "node:http";
import type { AddressInfo } from "node:net";
import { createProvider } from "../factory.js";

test("explicit Ollama endpoints remain isolated under conflicting ambient settings", async () => {
  const previous = {
    host: process.env.OLLAMA_HOST,
    sandbox: process.env.IS_SANDBOX,
  };
  const received: string[] = [];
  const servers = ["first", "second"].map((name) =>
    createServer((req, res) => {
      received.push(name);
      req.resume();
      res.setHeader("Content-Type", "application/x-ndjson");
      res.end(
        JSON.stringify({
          model: name,
          message: { role: "assistant", content: name },
          done: true,
          prompt_eval_count: 7,
          eval_count: 1,
        }) + "\n",
      );
    }),
  );
  try {
    for (const server of servers)
      await new Promise<void>((resolve) =>
        server.listen(0, "127.0.0.1", resolve),
      );
    process.env.OLLAMA_HOST = "http://127.0.0.1:1";
    process.env.IS_SANDBOX = "true";
    const providers = servers.map((server) =>
      createProvider({
        name: "local",
        type: "ollama",
        host: `http://localhost:${(server.address() as AddressInfo).port}`,
        defaultModel: "local",
        models: [{ name: "local", key: "local", contextWindowTokens: 8192 }],
      }),
    );
    for (const provider of providers) {
      for await (const event of provider.streamChat({
        model: "local",
        messages: [{ role: "user", content: "hello" }],
      }))
        void event;
      expect(
        provider.getCapabilities().features?.promptCaching.readTokens,
      ).toBe("unknown");
    }
    expect(received).toEqual(["first", "second"]);
    expect(process.env.OLLAMA_HOST).toBe("http://127.0.0.1:1");
    expect(process.env.IS_SANDBOX).toBe("true");
  } finally {
    for (const server of servers)
      await new Promise<void>((resolve) => server.close(() => resolve()));
    for (const [key, value] of [
      ["OLLAMA_HOST", previous.host],
      ["IS_SANDBOX", previous.sandbox],
    ]) {
      if (value === undefined) delete process.env[key!];
      else process.env[key!] = value;
    }
  }
});
