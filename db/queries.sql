-- Accuracy for each number of components k
SELECT k, AVG(correct) AS accuracy FROM predictions GROUP BY k ORDER BY k;

-- Wrongly recognised test faces at a given k
SELECT p.image_id, f.person_id AS true_person, p.predicted_id, p.distance
FROM predictions p JOIN face_images f ON f.image_id = p.image_id
WHERE p.k = 50 AND p.correct = 0;

-- Number of train / test images per person
SELECT person_id, split, COUNT(*) FROM face_images GROUP BY person_id, split;

-- Persons that are hardest to recognise (lowest accuracy over all k)
SELECT f.person_id, AVG(p.correct) AS acc
FROM predictions p JOIN face_images f ON f.image_id = p.image_id
GROUP BY f.person_id ORDER BY acc ASC LIMIT 5;
