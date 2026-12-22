import Lean.Data.Json
import RdkitRag

/-! Runs the proved functions on inputs from Python: one JSON case per line,
`{"fn": ..., "args": [...]}`, one JSON result per line. The tests compare them
with the Python functions (tests/test_lean.py). -/
open Lean RdkitRag

def dispatch (fn : String) (a : Array Json) : Except String Json := do
  let arg (i : Nat) : Except String Json := (a[i]?).elim (.error "missing argument") .ok
  match fn with
  | "escape" =>
    let s ← fromJson? (α := String) (← arg 0)
    return toJson (String.ofList (escape s.toList))
  | "closure" =>
    let edges ← fromJson? (α := List (String × List String)) (← arg 0)
    let start ← fromJson? (α := String) (← arg 1)
    let next := fun x => ((edges.lookup x).getD [])
    let fuel := 1 + (edges.map (·.2.length)).sum * 2 + edges.length
    match closure next fuel start with
    | some r => return toJson r
    | none => throw "out of fuel"
  | "line_chunks" =>
    let n (i : Nat) : Except String Nat := do fromJson? (← arg i)
    return toJson (lineChunks (← n 0) (← n 1) (← n 2) (← n 3))
  | "fuse" => return toJson (fuse (← fromJson? (← arg 0)) (← fromJson? (← arg 1)))
  | "without_dominated" =>
    return toJson (withoutDominated (← fromJson? (α := List (List String)) (← arg 0)))
  | "first_rank" =>
    return toJson (firstRank id (← fromJson? (α := List Bool) (← arg 0)))
  | "overlaps" =>
    let n (i : Nat) : Except String Nat := do fromJson? (← arg i)
    return toJson (overlaps (← n 0) (← n 1) (← n 2) (← n 3))
  | "largest" =>
    let limit ← fromJson? (α := Nat) (← arg 0)
    return toJson (largest (fun n => decide (n ≤ limit)) 0 (← fromJson? (← arg 1)))
  | _ => throw s!"unknown function {fn}"

partial def loop (input output : IO.FS.Stream) : IO Unit := do
  let line ← input.getLine
  if line.isEmpty then return
  let result := do
    let j ← Json.parse line
    dispatch (← j.getObjValAs? String "fn") (← j.getObjValAs? (Array Json) "args")
  match result with
  | .ok r => output.putStrLn r.compress
  | .error e => throw (IO.userError s!"{e}: {line}")
  loop input output

def main : IO Unit := do loop (← IO.getStdin) (← IO.getStdout)
