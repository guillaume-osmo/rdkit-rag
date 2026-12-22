/-! `chunker._line_chunks`: splitting a long function or file into chunks
drops no line. -/
namespace RdkitRag

/-- (first, last) line of each chunk of the lines `start..last`. -/
def lineChunks (start last size overlap : Nat) : List (Nat × Nat) :=
  if h : last < start then []
  else
    let stop := min (start + (max 1 size) - 1) last
    if h2 : last ≤ stop then [(start, stop)]
    else (start, stop) ::
      lineChunks (max (stop + 1 - min overlap (max 1 size - 1)) (start + 1)) last size overlap
termination_by last + 1 - start
decreasing_by omega

/-- The next chunk starts no later than the first line not covered yet. -/
theorem next_le (start stop overlap m i : Nat) (h1 : start ≤ stop) (h2 : stop < i) :
    max (stop + 1 - min overlap m) (start + 1) ≤ i := by omega

/-- Every line is in some chunk. -/
theorem lineChunks_cover (start last size overlap i : Nat) (h1 : start ≤ i) (h2 : i ≤ last) :
    ∃ c ∈ lineChunks start last size overlap, c.1 ≤ i ∧ i ≤ c.2 := by
  fun_induction lineChunks start last size overlap with
  | case1 start h => omega
  | case2 start h stop hs => exact ⟨_, List.mem_singleton.mpr rfl, h1, by simp only; omega⟩
  | case3 start h stop hs ih =>
    by_cases hi : i ≤ stop
    · exact ⟨_, List.mem_cons_self, h1, hi⟩
    · have hstop : start ≤ stop := by
        clear ih
        show start ≤ min (start + max 1 size - 1) last
        omega
      obtain ⟨c, hc, h⟩ := ih (next_le start stop overlap _ i hstop (Nat.lt_of_not_le hi))
      exact ⟨c, List.mem_cons_of_mem _ hc, h⟩

/-- Every chunk is non-empty, inside the range and at most `size` lines long. -/
theorem lineChunks_bounds (start last size overlap : Nat) :
    ∀ c ∈ lineChunks start last size overlap,
      start ≤ c.1 ∧ c.1 ≤ c.2 ∧ c.2 ≤ last ∧ c.2 + 1 - c.1 ≤ max 1 size := by
  fun_induction lineChunks start last size overlap with
  | case1 start h => simp
  | case2 start h stop hs =>
    intro c hc
    have := List.mem_singleton.mp hc
    subst this
    simp only
    omega
  | case3 start h stop hs ih =>
    intro c hc
    rcases List.mem_cons.mp hc with rfl | hc
    · simp only; omega
    · have := ih c hc; omega

end RdkitRag
