## Run `nim c -r tests/t_object_file.nim` after building BybyLang.

import std/[os, osproc, tempfiles]

when defined(macosx) or defined(linux):
  proc testObjectFile() =
    let compiler = currentSourcePath().parentDir.parentDir / "bybylang"
    doAssert fileExists(compiler), "Build BybyLang first"

    let dir = createTempDir("bybylang-object-", "")
    defer: removeDir(dir)
    putEnv("BYBYLANG_NIMCACHE", dir / "nimcache")
    let source = dir / "test.bybylang"
    let output = dir / "build output" / "calc"
    writeFile(source, """
function addToTotal(value: cint): cint {.cdecl, exportc: "bybylang_add", dynlib.}
  var total {.global.}: cint
  total += value
  return total

discard addToTotal(10)
""")
    let build = execCmdEx(quoteShellCommand([compiler, source, "--obj=" & output]))
    doAssert build.exitCode == 0, build.output

    let hostSource = dir / "main.c"
    let hostExe = dir / "host"
    writeFile(hostSource, """
void NimMain(void);
int bybylang_add(int value);

int main(void) {
    NimMain();
    return bybylang_add(5) == 15 ? 0 : 1;
}
""")
    let linkFlags = when defined(macosx):
      @["-framework", "Metal", "-framework", "Foundation", "-framework", "MetalPerformanceShaders"]
    else:
      @["-pthread", "-ldl", "-lm"]
    let link = execCmdEx(quoteShellCommand(@["cc", hostSource, output & ".o", "-o", hostExe] & linkFlags))
    doAssert link.exitCode == 0, link.output
    let run = execCmdEx(quoteShell(hostExe))
    doAssert run.exitCode == 0, run.output

  testObjectFile()
