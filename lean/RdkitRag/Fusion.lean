/-! `keyword.reciprocal_rank_fusion`, with exact fractions. -/
namespace RdkitRag

/-- The share one ranking gives to `x`: the sum of 1 / (k + rank). -/
def share (k : Nat) (x : Nat) : Nat → List Nat → Rat
  | _, [] => 0
  | rank, y :: t => (if y = x then 1 / ((k + rank : Nat) : Rat) else 0) + share k x (rank + 1) t

def fusedScore (k : Nat) (rankings : List (List Nat)) (x : Nat) : Rat :=
  (rankings.map (share k x 1)).sum

/-- Best score first; ties by index. -/
def before (score : Nat → Rat) (a b : Nat) : Bool :=
  decide (score b < score a) || (decide (score a = score b) && decide (a ≤ b))

def fuse (k : Nat) (rankings : List (List Nat)) : List Nat :=
  rankings.flatten.eraseDups.mergeSort (before (fusedScore k rankings))

theorem before_total (s : Nat → Rat) (a b : Nat) : before s a b || before s b a := by
  simp only [before, Bool.or_eq_true, Bool.and_eq_true, decide_eq_true_eq]
  by_cases h : s a = s b
  · rcases Nat.le_total a b with h' | h'
    · exact .inl (.inr ⟨h, h'⟩)
    · exact .inr (.inr ⟨h.symm, h'⟩)
  · rcases Rat.le_total (a := s a) (b := s b) with h' | h'
    · exact .inr (.inl (Rat.lt_of_le_of_ne h' h))
    · exact .inl (.inl (Rat.lt_of_le_of_ne h' (Ne.symm h)))

theorem rat_lt_trans {a b c : Rat} (h1 : a < b) (h2 : b < c) : a < c :=
  Rat.not_le.mp fun h => Rat.not_le.mpr h2 (Rat.le_trans h (Rat.le_of_lt h1))

theorem before_trans (s : Nat → Rat) (a b c : Nat) :
    before s a b → before s b c → before s a c := by
  simp only [before, Bool.or_eq_true, Bool.and_eq_true, decide_eq_true_eq]
  rintro (h1 | ⟨h1, h1'⟩) (h2 | ⟨h2, h2'⟩)
  · exact .inl (rat_lt_trans h2 h1)
  · exact .inl (h2 ▸ h1)
  · exact .inl (h1 ▸ h2)
  · exact .inr ⟨h1.trans h2, Nat.le_trans h1' h2'⟩

/-- Fusion neither loses nor invents a result. -/
theorem mem_fuse (k : Nat) (rankings : List (List Nat)) (x : Nat) :
    x ∈ fuse k rankings ↔ ∃ r ∈ rankings, x ∈ r := by
  simp [fuse, List.mem_mergeSort, List.mem_eraseDups, List.mem_flatten]

/-- Results are in order: each comes before all that follow it. -/
theorem fuse_sorted (k : Nat) (rankings : List (List Nat)) :
    (fuse k rankings).Pairwise (fun a b => before (fusedScore k rankings) a b) :=
  List.pairwise_mergeSort (before_trans _) (before_total _) _

end RdkitRag
