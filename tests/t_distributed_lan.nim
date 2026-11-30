## Loopback test of the LAN groups in distributed: share interleaving, payload
## encoding, rounds with a scaled merge, a rejected payload, a lost worker, a
## worker joining between rounds, garbage and a foreign application at the
## port, a refused worker, a coordinator restart and the final stop. Workers
## are child processes of this test; no GPU is used.
##
##   nim c -r -d:release --hints:off -o:/tmp/t_distributed_lan vendor/bybylang/tests/t_distributed_lan.nim

import std/[net, os, osproc, strutils]
import ../distributed
when defined(posix):
  from std/posix import alarm

const App = "lan-test/1"

var children: seq[Process]

proc check(condition: bool; message: string) =
  if condition: return
  echo "[test] FAIL: ", message
  for child in children:
    try: child.terminate()
    except CatchableError: discard
  quit(1)

proc request(command: string; values: openArray[float32] = []): string =
  var w: LanWriter
  w.putText(command)
  w.putArray(values)
  w.data

proc workerMain(endpoint, app: string; share: int) =
  ## Answers "sum" with [sum(values) * share, joins so far].
  when defined(posix): discard alarm(120)
  var joins = 0
  let setup = proc(member: int; payload: string) =
    if payload != "hello " & $member:
      raise newException(ValueError, "unexpected setup " & payload)
    inc joins
  let work = proc(payload: string): string =
    var r = initLanReader(payload)
    let command = r.takeText()
    let values = r.takeArray(float32, limit = 1024)
    r.finish()
    case command
    of "sum":
      var total = 0'f32
      for value in values: total += value
      var w: LanWriter
      w.putArray([total * float32(share), float32(joins)])
      result = w.data
    of "reject":
      raise newException(LanTaskRejected, "declined on purpose")
    of "crash":
      quit(3)
    else:
      raise newException(ValueError, "unknown command " & command)
  try:
    serveLan(endpoint, app, share, setup, work, backend = "none", build = "test", reconnectMs = 100)
  except LanRefused as error:
    echo "[test-worker] refused: ", error.msg
    quit(2)

proc startWorker(endpoint: string; share: int; app = App): Process =
  result = startProcess(getAppFilename(), args = ["--worker", endpoint, app, $share],
                        options = {poParentStreams})
  children.add(result)

proc shareOf(group: LanGroup; member: int): int =
  result = -1
  for m in group.workers:
    if m.id == member: return m.share

proc values(reply: LanReply): seq[float32] =
  var r = initLanReader(reply.payload)
  result = r.takeArray(float32, limit = 2)
  r.finish()

proc round(group: LanGroup; payload: proc(m: LanMember): string): seq[LanReply] =
  for m in group.workers:
    check(group.postWork(m.id, payload(m)), "post to worker " & $m.id)
  group.gatherReplies()

proc main() =
  if paramCount() == 4 and paramStr(1) == "--worker":
    workerMain(paramStr(2), paramStr(3), parseInt(paramStr(4)))
    return
  when defined(posix): discard alarm(120)

  let owners = interleaveShares([16, 32])
  var counts, leading = [0, 0]
  for row, owner in owners:
    inc counts[owner]
    if row < 12: inc leading[owner]
  check(owners.len == 48 and owners[0 ..< 6] == @[1, 0, 1, 1, 0, 1], "interleave order " & $owners)
  check(counts == [16, 32] and leading == [4, 8], "interleave counts " & $counts & " " & $leading)
  check(interleaveShares([2, 0, 1]) == @[0, 2, 0], "interleave with an idle owner")

  var w: LanWriter
  w.put(7'i64)
  w.putText("abc")
  w.putArray([1'f32, 2, 3])
  var r = initLanReader(w.data)
  check(r.take(int64) == 7 and r.takeText() == "abc", "decode a number and text")
  var sum = [10'f32, 10, 10]
  r.addArrayInto(sum, 0.5)
  r.finish()
  check(sum == [10.5'f32, 11, 11.5], "scaled array add " & $sum)
  var truncated = initLanReader(w.data[0 ..< 5])
  discard truncated.take(uint32)
  var raised = false
  try: discard truncated.take(int64)
  except LanError: raised = true
  check(raised, "a truncated payload raises")

  let setup: LanSetup = proc(member: LanMember): string = "hello " & $member.id
  var group = listenLan("127.0.0.1:0", App, localShare = 2, timeoutMs = 30_000, build = "test")
  let endpoint = group.lanAddress
  let port = endpoint.split(':')[^1]
  let first = startWorker(endpoint, 1)
  let second = startWorker(endpoint, 3)
  discard group.admitWorkers(setup, wait = 2)
  check(group.len == 2 and group.totalShare == 6, "two workers joined")

  var merged = [0'f32, 0]
  for reply in group.round(proc(m: LanMember): string = request("sum", [1'f32, 2, 3])):
    check(reply.status == lanResult, "sum reply " & $reply.status & " " & reply.payload)
    let answer = reply.values
    check(answer[0] == 6'f32 * float32(group.shareOf(reply.member)) and answer[1] == 1,
          "sum reply value " & $answer)
    var part = initLanReader(reply.payload)
    part.addArrayInto(merged, 0.5)
  check(merged == [12'f32, 1], "merged replies " & $merged)

  let rejectSmallest = proc(m: LanMember): string =
    if m.share == 1: request("reject") else: request("sum", [1'f32])
  for reply in group.round(rejectSmallest):
    let expected = if group.shareOf(reply.member) == 1: lanRejected else: lanResult
    check(reply.status == expected, "reply " & $reply.status & " for worker " & $reply.member)
  check(group.len == 2, "a rejected payload keeps the worker")

  let crashLargest = proc(m: LanMember): string =
    if m.share == 3: request("crash") else: request("sum", [2'f32])
  var lost = 0
  for reply in group.round(crashLargest):
    if reply.status == lanLost: inc lost
    else: check(reply.status == lanResult, "reply beside the crash " & $reply.status)
  check(lost == 1 and group.len == 1 and group.totalShare == 3, "the crashed worker is dropped")
  check(second.waitForExit() == 3, "the crashed worker's exit code")

  let third = startWorker(endpoint, 4)
  discard group.admitWorkers(setup, wait = 2)
  check(group.len == 2 and group.totalShare == 7, "a worker joins between rounds")

  let stray = newSocket()
  stray.connect("127.0.0.1", Port(parseInt(port)))
  stray.send(repeat('x', 32))
  sleep(200)
  discard group.admitWorkers(setup)
  check(group.len == 2, "garbage at the port is not admitted")
  stray.close()

  let foreign = startWorker(endpoint, 1, app = "other-app/1")
  while foreign.peekExitCode() == -1:
    discard group.admitWorkers(setup)
    sleep(50)
  check(foreign.peekExitCode() == 2 and group.len == 2, "a foreign application is refused")

  var fourth = -1
  for m in group.workers:
    if m.share == 4: fourth = m.id
  group.dropWorker(fourth, "removed by the test", refuse = true)
  check(third.waitForExit() == 2 and group.len == 1, "a refused worker exits")

  group.closeLan(finished = false)
  group = listenLan("127.0.0.1:" & port, App, localShare = 2, timeoutMs = 30_000, build = "test")
  discard group.admitWorkers(setup, wait = 1)
  for reply in group.round(proc(m: LanMember): string = request("sum", [5'f32])):
    check(reply.status == lanResult and reply.values[1] == 2, "the worker rejoins a restarted coordinator")
  group.closeLan(finished = true)
  check(first.waitForExit() == 0, "the worker exits when the coordinator finishes")
  for child in children: child.close()
  echo "[test] LAN group checks passed"

main()
