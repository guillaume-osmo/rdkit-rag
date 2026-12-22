/-! `ontology.closure`: everything reachable in a relation. It decides whether
the ontology has cycles, and gives a concept's ancestors. -/
namespace RdkitRag

variable {α : Type} [DecidableEq α]

/-- `y` is reachable from `x` by one or more edges. -/
inductive Reach (next : α → List α) : α → α → Prop
  | edge {x y} : y ∈ next x → Reach next x y
  | step {x y z} : Reach next x y → z ∈ next y → Reach next x z

/-- The work-list search. `none` means the fuel ran out before it finished. -/
def search (next : α → List α) : Nat → List α → List α → Option (List α)
  | _, [], seen => some seen
  | 0, _ :: _, _ => none
  | n + 1, x :: todo, seen =>
    if x ∈ seen then search next n todo seen
    else search next n (next x ++ todo) (x :: seen)

def closure (next : α → List α) (fuel : Nat) (start : α) : Option (List α) :=
  search next fuel (next start) []

theorem search_sound (next : α → List α) (s : α) :
    ∀ n todo seen r, search next n todo seen = some r →
      (∀ y ∈ todo, Reach next s y) → (∀ y ∈ seen, Reach next s y) →
      ∀ y ∈ r, Reach next s y := by
  intro n
  induction n with
  | zero =>
    intro todo seen r h ht hs
    cases todo with
    | nil => simp [search] at h; subst h; exact hs
    | cons => simp [search] at h
  | succ n ih =>
    intro todo seen r h ht hs
    cases todo with
    | nil => simp [search] at h; subst h; exact hs
    | cons x t =>
      simp only [search] at h
      have hx : Reach next s x := ht x (by simp)
      have ht' : ∀ y ∈ t, Reach next s y := fun y hy => ht y (by simp [hy])
      split at h
      · exact ih t seen r h ht' hs
      · refine ih _ _ r h ?_ ?_
        · intro y hy
          rcases List.mem_append.mp hy with hy | hy
          · exact .step hx hy
          · exact ht' y hy
        · intro y hy
          rcases List.mem_cons.mp hy with rfl | hy
          · exact hx
          · exact hs y hy

theorem search_closed (next : α → List α) :
    ∀ n todo seen r, search next n todo seen = some r →
      (∀ x ∈ seen, ∀ y ∈ next x, y ∈ seen ∨ y ∈ todo) →
      (∀ y, y ∈ seen ∨ y ∈ todo → y ∈ r) ∧ (∀ x ∈ r, ∀ y ∈ next x, y ∈ r) := by
  intro n
  induction n with
  | zero =>
    intro todo seen r h hc
    cases todo with
    | nil => simp [search] at h; subst h; simpa using hc
    | cons => simp [search] at h
  | succ n ih =>
    intro todo seen r h hc
    cases todo with
    | nil => simp [search] at h; subst h; simpa using hc
    | cons x t =>
      simp only [search] at h
      split at h
      · rename_i hx
        obtain ⟨h1, h2⟩ := ih t seen r h (by
          intro a ha y hy
          rcases hc a ha y hy with h | h
          · exact .inl h
          · rcases List.mem_cons.mp h with rfl | h
            · exact .inl hx
            · exact .inr h)
        refine ⟨?_, h2⟩
        intro y hy
        rcases hy with hy | hy
        · exact h1 y (.inl hy)
        · rcases List.mem_cons.mp hy with rfl | hy
          · exact h1 _ (.inl hx)
          · exact h1 y (.inr hy)
      · obtain ⟨h1, h2⟩ := ih _ _ r h (by
          intro a ha y hy
          rcases List.mem_cons.mp ha with rfl | ha
          · exact .inr (List.mem_append.mpr (.inl hy))
          · rcases hc a ha y hy with h | h
            · exact .inl (List.mem_cons.mpr (.inr h))
            · rcases List.mem_cons.mp h with rfl | h
              · exact .inl (by simp)
              · exact .inr (List.mem_append.mpr (.inr h)))
        refine ⟨?_, h2⟩
        intro y hy
        apply h1
        rcases hy with hy | hy
        · exact .inl (List.mem_cons.mpr (.inr hy))
        · rcases List.mem_cons.mp hy with rfl | hy
          · exact .inl (by simp)
          · exact .inr (List.mem_append.mpr (.inr hy))

/-- The closure is exactly what is reachable: nothing extra, nothing missed. -/
theorem mem_closure_iff (next : α → List α) (fuel : Nat) (s : α) (r : List α)
    (h : closure next fuel s = some r) (y : α) : y ∈ r ↔ Reach next s y := by
  constructor
  · exact search_sound next s fuel _ [] r h (fun _ hy => .edge hy) (by simp) y
  · obtain ⟨h1, h2⟩ := search_closed next fuel _ [] r h (by simp)
    intro hy
    induction hy with
    | edge he => exact h1 _ (.inr he)
    | step _ he ih => exact h2 _ ih _ he

/-- The cycle check is right: a node is in its own closure exactly when a path
leads back to it. -/
theorem cycle_iff (next : α → List α) (fuel : Nat) (s : α) (r : List α)
    (h : closure next fuel s = some r) : s ∈ r ↔ Reach next s s :=
  mem_closure_iff next fuel s r h s

end RdkitRag
