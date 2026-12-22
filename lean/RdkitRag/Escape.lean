/-! `rdf.literal`: writing a string in Turtle loses nothing. -/
namespace RdkitRag

def escapeChar : Char → List Char
  | '\\' => ['\\', '\\']
  | '"' => ['\\', '"']
  | '\n' => ['\\', 'n']
  | '\r' => ['\\', 'r']
  | '\t' => ['\\', 't']
  | c => [c]

def escape (s : List Char) : List Char := s.flatMap escapeChar

/-- Read an escaped string back; `none` if it is malformed or contains a bare
quote, which would end the string early. -/
def unescape : List Char → Option (List Char)
  | [] => some []
  | '\\' :: '\\' :: t => (unescape t).map ('\\' :: ·)
  | '\\' :: '"' :: t => (unescape t).map ('"' :: ·)
  | '\\' :: 'n' :: t => (unescape t).map ('\n' :: ·)
  | '\\' :: 'r' :: t => (unescape t).map ('\r' :: ·)
  | '\\' :: 't' :: t => (unescape t).map ('\t' :: ·)
  | '\\' :: _ => none
  | '"' :: _ => none
  | c :: t => (unescape t).map (c :: ·)

/-- Round trip: reading an escaped string gives the original. In particular an
escaped string never contains a bare quote. -/
theorem unescape_escape (s : List Char) : unescape (escape s) = some s := by
  induction s with
  | nil => rfl
  | cons c t ih =>
    show unescape (escapeChar c ++ escape t) = some (c :: t)
    unfold escapeChar
    split <;> simp_all [unescape]

end RdkitRag
