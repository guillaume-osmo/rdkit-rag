/-! `rdf.ontology_to_turtle`: writing concepts as (subject, predicate, object)
statements and collecting them again gives the same ontology. A concept is an
id and, for each field (label, broader, code, ...), a list of values. -/
namespace RdkitRag

structure Concept (F : Type) where
  id : String
  values : F → List String

abbrev Triple (F : Type) := String × F × String

variable {F : Type} [DecidableEq F]

def conceptTriples (fields : List F) (c : Concept F) : List (Triple F) :=
  fields.flatMap fun f => (c.values f).map fun v => (c.id, f, v)

def toTriples (fields : List F) (o : List (Concept F)) : List (Triple F) :=
  o.flatMap (conceptTriples fields)

def valuesOf (ts : List (Triple F)) (id : String) (f : F) : List String :=
  (ts.filter fun t => t.1 = id ∧ t.2.1 = f).map (·.2.2)

def fromTriples (ids : List String) (ts : List (Triple F)) : List (Concept F) :=
  ids.map fun id => ⟨id, valuesOf ts id⟩

theorem valuesOf_append (a b : List (Triple F)) (id : String) (f : F) :
    valuesOf (a ++ b) id f = valuesOf a id f ++ valuesOf b id f := by
  simp [valuesOf]

theorem valuesOf_field (id id' : String) (f g : F) (vs : List String) :
    valuesOf (vs.map fun v => (id', g, v)) id f = if id' = id ∧ g = f then vs else [] := by
  induction vs with
  | nil => simp [valuesOf]
  | cons v t ih =>
    by_cases h1 : id' = id <;> by_cases h2 : g = f <;> simp_all [valuesOf]

theorem valuesOf_other (fields : List F) (c : Concept F) (id : String) (f : F)
    (h : c.id ≠ id) : valuesOf (conceptTriples fields c) id f = [] := by
  induction fields with
  | nil => rfl
  | cons g t ih =>
    show valuesOf (_ ++ conceptTriples t c) id f = []
    rw [valuesOf_append, valuesOf_field, ih]
    simp [h]

theorem valuesOf_absent (fields : List F) (c : Concept F) (f : F) (h : f ∉ fields) :
    valuesOf (conceptTriples fields c) c.id f = [] := by
  induction fields with
  | nil => rfl
  | cons g t ih =>
    show valuesOf (_ ++ conceptTriples t c) c.id f = []
    rw [valuesOf_append, valuesOf_field, ih (by simp_all)]
    have : g ≠ f := by rintro rfl; simp at h
    simp [this]

theorem valuesOf_own (fields : List F) (hn : fields.Nodup) (c : Concept F) (f : F)
    (h : f ∈ fields) : valuesOf (conceptTriples fields c) c.id f = c.values f := by
  induction fields with
  | nil => cases h
  | cons g t ih =>
    show valuesOf (_ ++ conceptTriples t c) c.id f = _
    obtain ⟨hg, hn⟩ := List.nodup_cons.mp hn
    rw [valuesOf_append, valuesOf_field]
    rcases List.mem_cons.mp h with rfl | h
    · rw [valuesOf_absent t c f hg]; simp
    · have : g ≠ f := by rintro rfl; exact hg h
      rw [ih hn h]; simp [this]

theorem valuesOf_missing (fields : List F) (o : List (Concept F)) (id : String) (f : F)
    (h : id ∉ o.map (·.id)) : valuesOf (toTriples fields o) id f = [] := by
  induction o with
  | nil => rfl
  | cons c t ih =>
    show valuesOf (_ ++ toTriples fields t) id f = []
    simp only [List.map_cons, List.mem_cons, not_or] at h
    rw [valuesOf_append, valuesOf_other fields c id f (Ne.symm h.1), ih h.2]; rfl

/-- Round trip: with distinct ids and every field listed once, nothing is lost
or mixed up. (Distinct ids are what `Ontology.problems` checks first.) -/
theorem fromTriples_toTriples (fields : List F) (hf : ∀ f, f ∈ fields) (hn : fields.Nodup)
    (o : List (Concept F)) (ho : (o.map (·.id)).Nodup) :
    fromTriples (o.map (·.id)) (toTriples fields o) = o := by
  have key : ∀ c ∈ o, ∀ f, valuesOf (toTriples fields o) c.id f = c.values f := by
    induction o with
    | nil => simp
    | cons d t ih =>
      intro c hc f
      show valuesOf (_ ++ toTriples fields t) c.id f = _
      obtain ⟨hd, ht⟩ := List.nodup_cons.mp ho
      rw [valuesOf_append]
      rcases List.mem_cons.mp hc with rfl | hc
      · rw [valuesOf_own fields hn c f (hf f), valuesOf_missing fields t c.id f hd]; simp
      · have hne : d.id ≠ c.id := by
          intro h; exact hd (by show d.id ∈ _; rw [h]; exact List.mem_map_of_mem hc)
        rw [valuesOf_other fields d c.id f hne, ih ht c hc f]; rfl
  unfold fromTriples
  rw [List.map_map]
  conv => rhs; rw [← List.map_id o]
  apply List.map_congr_left
  intro c hc
  show Concept.mk c.id (valuesOf (toTriples fields o) c.id) = c
  rw [show valuesOf (toTriples fields o) c.id = c.values from funext (key c hc)]

end RdkitRag
