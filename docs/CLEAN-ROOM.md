# Clean-room policy

OpenMetal is a new implementation of an API. To keep it that way:

## Allowed sources

- **Names from Apple's public headers.** Class, method, property and enum names
  are what a program must use to call the API. `tools/extract_api_index.py`
  records only these names, never the comments or documentation text.
- **Files made by running Apple's tools on our own inputs.** For example, we
  write a Metal source file ourselves, compile it, and study the output
  (`samples/` and the `Metal samples` workflow). Observations about those files
  are the basis of `docs/AIR.md`.
- **Open specifications and open source software**: the LLVM bitcode format and
  LLVM's source, the SPIR-V specification, and similar. LLVM's tools (version
  14) are used only to check our own reader.
- **Behaviour described in Apple's public documentation**, written up in our own words.

## Not allowed

- Copying, translating or adapting Apple source code, headers' text, or
  documentation text.
- Disassembling, decompiling or tracing Apple's binaries or frameworks to learn
  how they work.
- Using Apple's runtime libraries in this repository.

## Practice

- When a behaviour is uncertain, write a small Metal source file, compile it,
  and look at the result. Record what was seen and mark guesses as "assumed".
- `docs/AIR.md` says which facts were observed and which are assumed.
- Do not paste text from Apple documentation into comments or docs.

This is a working agreement for contributors, not legal advice. Anyone who
needs certainty about licensing or trademarks should ask a lawyer. The name
"Metal" is a trademark of Apple Inc.; this project is not affiliated with Apple.
