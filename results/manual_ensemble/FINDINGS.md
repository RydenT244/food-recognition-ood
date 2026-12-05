## Findings from the ten-image experiment

- **Ensemble:** 4/5 known images correctly labeled; 0/5 known images rejected; 4/5 unknown images detected.
- **Failures:** pizza was accepted as sushi (2 unknown votes). Lobster bisque was accepted as ramen (1 unknown vote). The soup presentation resembles a familiar soup category, but this visual observation does not prove which features caused the error.
- Dumplings and spaghetti bolognese were rejected by a narrow 3–2 vote; waffles received 4 unknown votes and edamame 3.
- Cosine detected 5/5 unknowns but rejected 1/5 knowns. Softmax detected 3/5 unknowns and rejected 1/5 knowns. The ensemble improved unknown recall versus softmax on this particular sample, while avoiding its false rejection; it did not beat cosine's unknown recall.
- Pizza has unusual red lighting; that is a possible explanation for its classification error, not a proven cause. The ensemble only votes on rejection, so it cannot repair every accepted food-label error.

**Conclusion:** combining decisions can change the balance between rejecting unfamiliar food and retaining familiar food. Ten examples are too few to establish improved general accuracy, and the detectors share a backbone. Do not tune the rule using these results and continue calling these images untouched. A larger, newly reserved evaluation would be needed for stronger claims.
