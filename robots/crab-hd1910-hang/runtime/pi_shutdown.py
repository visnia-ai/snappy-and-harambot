"""One paired iPhone can request poweroff. No command, path or key comes from the network."""
import base64
import secrets
import subprocess
import tempfile
import time
from pathlib import Path

KEY = Path.home() / ".config/snappy/shutdown.pub"


def poweroff():
    # Do not prompt or wait for the service running this command to exit.
    subprocess.run(["/usr/bin/sudo", "-n", "/usr/bin/systemctl", "--no-block", "poweroff"],
                   check=True, timeout=4, stdin=subprocess.DEVNULL)


class Pairing:
    def __init__(self, path, action):
        self.path, self.action = path, action
        self.identity = "".join(path.read_text().strip().splitlines()[1:-1])

    def verify(self, challenge, signature):
        if not isinstance(signature, str) or len(signature) > 104:
            return False
        try:
            sig = base64.b64decode(signature, validate=True)
            with tempfile.NamedTemporaryFile() as f:
                f.write(sig)
                f.flush()
                return subprocess.run(["/usr/bin/openssl", "dgst", "-sha256", "-verify", str(self.path),
                                       "-signature", f.name], input=("snappy-shutdown-v1/" + challenge).encode(),
                                      capture_output=True, timeout=2).returncode == 0
        except (ValueError, OSError, subprocess.SubprocessError):
            return False


class ShutdownSession:
    """Single-use challenge per socket, valid only during the same disarmed interval."""
    def __init__(self, pairing):
        self.pairing = pairing
        self.nonce = None
        self.expires = 0

    def advertise(self, snap, generation):
        if not self.pairing:
            return
        snap["shutdown_key"] = self.pairing.identity
        if (snap["mode"] != "off" or snap["shutdown_pending"] or snap["torque_unknown"]
                or snap["power"]["left_on"] or snap["power"]["lowering"] or snap["missing"]):
            self.nonce = None
            return
        if not self.nonce or time.monotonic() >= self.expires or self.generation != generation:
            self.generation = generation
            self.nonce = secrets.token_hex(32)
            self.expires = time.monotonic() + 15
        snap["shutdown_challenge"] = self.nonce

    def consume(self, ctl, msg):
        # Called on the socket event loop. Verification and servo reads run in the executor.
        challenge, generation, expires = self.nonce, getattr(self, "generation", None), self.expires
        self.nonce = None
        if not challenge or msg.get("challenge") != challenge or time.monotonic() >= expires:
            return lambda: "expired or unpaired"

        def run():
            if not self.pairing.verify(challenge, msg.get("signature")):
                return "phone signature invalid"
            return ctl.request_shutdown(generation, expires, self.pairing.action)
        return run
