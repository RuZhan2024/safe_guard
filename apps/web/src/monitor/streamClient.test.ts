import type { PoseFrame, ServerMessage } from "./protocol";
import { type SocketLike, StreamClient } from "./streamClient";

class FakeSocket implements SocketLike {
  static all: FakeSocket[] = [];
  readyState = 0;
  onopen: ((ev: Event) => void) | null = null;
  onclose: ((ev: CloseEvent) => void) | null = null;
  onmessage: ((ev: MessageEvent) => void) | null = null;
  onerror: ((ev: Event) => void) | null = null;
  sent: string[] = [];
  closedWith: number | null = null;

  constructor(readonly url: string) {
    FakeSocket.all.push(this);
  }
  send(data: string): void {
    this.sent.push(data);
  }
  close(code = 1000): void {
    this.closedWith = code;
  }
  // test helpers
  accept(): void {
    this.readyState = 1;
    this.receive({
      type: "hello",
      session_id: "s",
      model_version: "m",
      preset: "balanced",
      window_s: 2,
      stride_s: 0.25,
    });
  }
  receive(msg: ServerMessage): void {
    this.onmessage?.({ data: JSON.stringify(msg) } as MessageEvent);
  }
  drop(code = 1006): void {
    this.readyState = 3;
    this.onclose?.({ code } as CloseEvent);
  }
  frames(): PoseFrame[] {
    return this.sent.flatMap((s) => (JSON.parse(s) as { frames: PoseFrame[] }).frames);
  }
}

const frame = (t_ms: number): PoseFrame => ({ t_ms, landmarks: null, visibility: null });

function client(extra: Partial<ConstructorParameters<typeof StreamClient>[1]> = {}) {
  const messages: ServerMessage[] = [];
  const connection: string[] = [];
  const fatal: string[] = [];
  const c = new StreamClient("ws://x/stream", {
    onMessage: (m) => messages.push(m),
    onConnection: (s) => connection.push(s),
    onFatal: (r) => fatal.push(r),
    socketFactory: (u) => new FakeSocket(u),
    batchMs: 100,
    reconnectDelaysMs: [50],
    ...extra,
  });
  return { c, messages, connection, fatal };
}

beforeEach(() => {
  FakeSocket.all = [];
  vi.useFakeTimers();
});
afterEach(() => vi.useRealTimers());

describe("StreamClient", () => {
  it("connects, batches frames and passes messages on", async () => {
    const { c, messages } = client();
    const ready = c.connect();
    const ws = FakeSocket.all[0]!;
    ws.accept();
    await ready;
    c.send(frame(0));
    c.send(frame(40));
    expect(ws.sent).toHaveLength(0);
    vi.advanceTimersByTime(100);
    expect(ws.frames().map((f) => f.t_ms)).toEqual([0, 40]);
    ws.receive({ type: "pong" });
    expect(messages.map((m) => m.type)).toEqual(["hello", "pong"]);
  });

  it("keeps frames while reconnecting and sends them afterwards", async () => {
    const { c, connection } = client();
    const ready = c.connect();
    FakeSocket.all[0]!.accept();
    await ready;
    FakeSocket.all[0]!.drop();
    expect(connection).toEqual(["reconnecting"]);
    c.send(frame(1000));
    c.send(frame(1040));
    vi.advanceTimersByTime(50);
    const ws2 = FakeSocket.all[1]!;
    ws2.accept();
    expect(connection).toEqual(["reconnecting", "open"]);
    expect(ws2.frames().map((f) => f.t_ms)).toEqual([1000, 1040]);
  });

  it("limits the backlog to the newest frames", async () => {
    const { c } = client({ backlogMs: 1000 });
    const ready = c.connect();
    FakeSocket.all[0]!.accept();
    await ready;
    FakeSocket.all[0]!.drop();
    for (let t = 0; t <= 3000; t += 100) c.send(frame(t));
    expect(c.backlog).toBe(11); // 2000..3000
    expect(c.dropped).toBe(20);
  });

  it.each([4401, 4404, 4409])("stops on close code %i", async (code) => {
    const { c, fatal } = client();
    const ready = c.connect();
    FakeSocket.all[0]!.accept();
    await ready;
    FakeSocket.all[0]!.drop(code);
    vi.advanceTimersByTime(1000);
    expect(FakeSocket.all).toHaveLength(1);
    expect(fatal).toHaveLength(1);
  });

  it("rejects when the first connection fails", async () => {
    const { c } = client();
    const ready = c.connect();
    FakeSocket.all[0]!.drop(1006);
    await expect(ready).rejects.toThrow("could not connect");
  });

  it("gives up after too many reconnect attempts", async () => {
    const { c, fatal } = client({ maxReconnects: 2 });
    const ready = c.connect();
    FakeSocket.all[0]!.accept();
    await ready;
    FakeSocket.all[0]!.drop();
    vi.advanceTimersByTime(50);
    FakeSocket.all[1]!.drop();
    vi.advanceTimersByTime(50);
    FakeSocket.all[2]!.drop();
    expect(fatal).toEqual(["lost the connection to the server"]);
  });

  it("flushes on close", async () => {
    const { c } = client();
    const ready = c.connect();
    const ws = FakeSocket.all[0]!;
    ws.accept();
    await ready;
    c.send(frame(5));
    c.close();
    expect(ws.frames().map((f) => f.t_ms)).toEqual([5]);
    expect(ws.closedWith).toBe(1000);
  });
});
