## Run `nim c -r tests/t_shared_library.nim` after building BybyLang.

import std/[dynlib, os, osproc, tempfiles]

proc testSharedLibrary() =
  let compiler = currentSourcePath().parentDir.parentDir / "bybylang".addFileExt(ExeExt)
  doAssert fileExists(compiler), "Build BybyLang first"

  let dir = createTempDir("bybylang-shared-", "")
  defer: removeDir(dir)
  putEnv("BYBYLANG_NIMCACHE", dir / "nimcache")
  let source = dir / "test.bybylang"
  let output = dir / "build output" / "libbybylang_test"
  writeFile(source, """
function addToTotal(value: cint): cint {.cdecl, exportc: "bybylang_add", dynlib.}
  var total {.global.}: cint
  total += value
  return total

discard addToTotal(10)
""")

  let build = execCmdEx(quoteShellCommand([compiler, source, "--lib=" & output]))
  doAssert build.exitCode == 0, build.output
  let library = loadLib(output.addFileExt(DynlibFormat.splitFile.ext))
  doAssert library != nil, "Could not load the generated shared library"
  defer: unloadLib(library)

  type Add = proc(value: cint): cint {.cdecl.}
  let add = cast[Add](symAddr(library, "bybylang_add"))
  doAssert add != nil, "Could not find the exported function"
  doAssert add(5) == 15

testSharedLibrary()
