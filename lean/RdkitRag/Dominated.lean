/-! `ontology.without_dominated`: dropping less specific concepts never drops
a subject altogether. A match is modelled by its list of words. -/
namespace RdkitRag

variable {α : Type} [DecidableEq α]

def within (a b : List α) : Bool := a.all (· ∈ b)

/-- `a` is a proper subset of `b`. -/
def properlyWithin (a b : List α) : Bool := within a b && !within b a

def withoutDominated (ms : List (List α)) : List (List α) :=
  ms.filter fun m => !ms.any (properlyWithin m)

theorem within_iff {a b : List α} : within a b = true ↔ ∀ x ∈ a, x ∈ b := by
  simp [within]

theorem properlyWithin_trans {a b c : List α} (h1 : properlyWithin a b = true)
    (h2 : properlyWithin b c = true) : properlyWithin a c = true := by
  simp only [properlyWithin, Bool.and_eq_true, Bool.not_eq_true', ← Bool.not_eq_true,
    within_iff] at *
  exact ⟨fun x hx => h2.1 x (h1.1 x hx), fun h => h1.2 fun x hx => h x (h2.1 x hx)⟩

theorem properlyWithin_irrefl (a : List α) : properlyWithin a a = false := by
  simp [properlyWithin]

omit [DecidableEq α] in
theorem countP_lt {p q : List α → Bool} {l : List (List α)} (hpq : ∀ x, p x → q x)
    {a : List α} (ha : a ∈ l) (hq : q a) (hp : p a = false) : l.countP p < l.countP q := by
  induction l with
  | nil => cases ha
  | cons b t ih =>
    have hle : t.countP p ≤ t.countP q := List.countP_mono_left fun x _ => hpq x
    rcases List.mem_cons.mp ha with rfl | ha
    · simp [hq, hp]; omega
    · have := ih ha
      have hb := hpq b
      simp only [List.countP_cons]
      cases h : p b <;> cases h' : q b <;> simp_all <;> omega

/-- Whatever is dropped is covered by something kept that says at least as
much. So a question that names any concept keeps at least one. -/
theorem kept_covers (ms : List (List α)) (m : List α) (hm : m ∈ ms) :
    ∃ k ∈ withoutDominated ms, ∀ x ∈ m, x ∈ k := by
  generalize hn : ms.countP (properlyWithin m) = n
  induction n using Nat.strongRecOn generalizing m with
  | _ n ih =>
    by_cases h : ms.any (properlyWithin m) = true
    · obtain ⟨m', hm', hlt⟩ := List.any_eq_true.mp h
      have hc : ms.countP (properlyWithin m') < ms.countP (properlyWithin m) :=
        countP_lt (fun x hx => properlyWithin_trans hlt hx) hm' hlt (properlyWithin_irrefl m')
      obtain ⟨k, hk, hsub⟩ := ih _ (hn ▸ hc) m' hm' rfl
      have h1 := within_iff.mp (Bool.and_eq_true _ _ ▸ hlt : _ ∧ _).1
      exact ⟨k, hk, fun x hx => hsub x (h1 x hx)⟩
    · exact ⟨m, List.mem_filter.mpr ⟨hm, by simpa using h⟩, fun _ h => h⟩

end RdkitRag
