Qwen3-1.7B SDT elastic phone-test file (temporary, remove later)

Real checkpoint file: dual-ternary + elastic INT4, KLD 0.28205
(canonical protocol, arm A step 64). sdt.nibble9=1 exact pair-nibble
resident layout. Vocab asym6 stored in INT8 asym container.

Join parts in order to rebuild:
  qwen3-1.7b-sdt-elastic-kld028205-nibble9.gguf
Parts: 23 files, part-00 .. part-22, 40 MiB each except last.
Linux/macOS: cat part-* > qwen3-1.7b-sdt-elastic-kld028205-nibble9.gguf
Windows PowerShell: cmd /c copy /b part-00+part-01+... qwen3-1.7b-sdt-elastic-kld028205-nibble9.gguf

Size: 955031232 bytes
SHA256: f994889b919caba3176bcd4cdaa4bee91ed1f56d115e97e0c4a13bdae432db42

Nikan Wystāf, ChukarAI
