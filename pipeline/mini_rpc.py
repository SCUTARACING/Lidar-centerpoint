"""极简 msgpack-rpc 客户端 (AirSim/FSDS 协议), 避免 msgpack-rpc-python 的旧依赖."""
import socket, msgpack

class MiniRPC:
    def __init__(self, host="127.0.0.1", port=41451, timeout=30.0):
        self.sock = socket.create_connection((host, port), timeout=timeout)
        self.sock.settimeout(timeout)
        self.msgid = 0
        self.unpacker = msgpack.Unpacker(raw=False)

    def call(self, method, *args):
        self.msgid += 1
        self.sock.sendall(msgpack.packb([0, self.msgid, method, list(args)], use_bin_type=True))
        while True:
            chunk = self.sock.recv(1 << 20)
            if not chunk:
                raise ConnectionError("RPC connection closed")
            self.unpacker.feed(chunk)
            for msg in self.unpacker:
                if isinstance(msg, (list, tuple)) and msg and msg[0] == 1:
                    if msg[2]:
                        raise RuntimeError(f"RPC error: {msg[2]}")
                    return msg[3]

    def close(self):
        try:
            self.sock.close()
        except OSError:
            pass
