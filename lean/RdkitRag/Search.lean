/-! Smaller functions: the rank used by the benchmark, the citation check,
and the cut that fits a source into the context. -/
namespace RdkitRag

/-- `evaluation.first_relevant_rank` (1-based). -/
def firstRank (p : α → Bool) : List α → Option Nat
  | [] => none
  | x :: t => if p x then some 1 else (firstRank p t).map (· + 1)

theorem firstRank_none (p : α → Bool) (l : List α) :
    firstRank p l = none ↔ ∀ x ∈ l, p x = false := by
  induction l with
  | nil => simp [firstRank]
  | cons x t ih => cases h : p x <;> simp [firstRank, h, ih]

/-- The rank is of a relevant result, and no earlier result is relevant. -/
theorem firstRank_first (p : α → Bool) (l : List α) (r : Nat) (h : firstRank p l = some r) :
    ∃ pre x post, l = pre ++ x :: post ∧ pre.length + 1 = r ∧ p x = true ∧
      ∀ y ∈ pre, p y = false := by
  induction l generalizing r with
  | nil => simp [firstRank] at h
  | cons x t ih =>
    cases hx : p x with
    | true => simp [firstRank, hx] at h; exact ⟨[], x, t, by simp, by simpa using h, hx, by simp⟩
    | false =>
      simp only [firstRank, hx] at h
      obtain ⟨r', hr', rfl⟩ := Option.map_eq_some_iff.mp h
      obtain ⟨pre, y, post, rfl, hl, hy, hpre⟩ := ih r' hr'
      refine ⟨x :: pre, y, post, by simp, by simp [hl], hy, ?_⟩
      intro z hz
      rcases List.mem_cons.mp hz with rfl | hz
      · exact hx
      · exact hpre z hz

/-- `citations.check_citations`: the test for "the lines overlap". -/
def overlaps (s1 e1 s2 e2 : Nat) : Bool := decide (s1 ≤ e2) && decide (s2 ≤ e1)

/-- It is true exactly when some line is in both ranges. -/
theorem overlaps_iff (s1 e1 s2 e2 : Nat) (h1 : s1 ≤ e1) (h2 : s2 ≤ e2) :
    overlaps s1 e1 s2 e2 = true ↔ ∃ i, (s1 ≤ i ∧ i ≤ e1) ∧ (s2 ≤ i ∧ i ≤ e2) := by
  simp only [overlaps, Bool.and_eq_true, decide_eq_true_eq]
  constructor
  · intro h; exact ⟨max s1 s2, by omega, by omega⟩
  · rintro ⟨i, _, _⟩; omega

/-- `answering._shortened`: binary search for how many lines fit. -/
def largest (fits : Nat → Bool) (low high : Nat) : Nat :=
  if h : low < high then
    let middle := (low + high + 1) / 2
    if fits middle then largest fits middle high else largest fits low (middle - 1)
  else low
termination_by high - low
decreasing_by all_goals omega

/-- If fewer lines always fit when more do, the result fits and one line more
doesn't: it is the largest that fits. -/
theorem largest_spec (fits : Nat → Bool) (mono : ∀ a b, a ≤ b → fits b → fits a)
    (low high : Nat) (hle : low ≤ high) (hlow : fits low) :
    fits (largest fits low high) = true ∧ largest fits low high ≤ high ∧
      ∀ n, n ≤ high → fits n → n ≤ largest fits low high := by
  fun_induction largest fits low high with
  | case1 low high h middle hf ih => exact ih (by omega) hf
  | case2 low high h middle hf ih =>
    obtain ⟨h1, h2, h3⟩ := ih (by omega) hlow
    refine ⟨h1, by omega, fun n hn hfn => ?_⟩
    by_cases hc : n ≤ middle - 1
    · exact h3 n hc hfn
    · exact absurd (mono middle n (by omega) hfn) hf
  | case3 low high h => exact ⟨hlow, hle, fun n hn _ => by omega⟩

end RdkitRag
