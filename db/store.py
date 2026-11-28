import os, sqlite3
import numpy as np

HERE = os.path.dirname(__file__)


def connect(path="eigenfaces.db"):
    con = sqlite3.connect(path)
    con.executescript(open(os.path.join(HERE, "schema.sql")).read())
    return con


def load_faces(con, images, labels, test_per_person=2):
    """images (n,64,64), labels (n,). Last `test_per_person` shots of each person -> test."""
    for t in ("predictions", "feature_vectors", "face_images", "persons"):
        con.execute(f"DELETE FROM {t}")
    total = {}
    for lab in labels:
        total[int(lab)] = total.get(int(lab), 0) + 1
    for lab in total:
        con.execute("INSERT INTO persons(person_id,label) VALUES(?,?)", (lab, lab))
    seen = {}
    for img, lab in zip(images, labels):
        lab = int(lab); seen[lab] = seen.get(lab, 0) + 1
        split = "test" if seen[lab] > total[lab] - test_per_person else "train"
        con.execute("INSERT INTO face_images(person_id,split,pixels) VALUES(?,?,?)",
                    (lab, split, np.asarray(img, np.float32).tobytes()))
    con.commit()


def get_split(con, split):
    rows = con.execute("SELECT image_id, person_id, pixels FROM face_images "
                       "WHERE split=? ORDER BY image_id", (split,)).fetchall()
    ids = [r[0] for r in rows]; y = np.array([r[1] for r in rows])
    X = np.stack([np.frombuffer(r[2], np.float32) for r in rows]).astype(np.float64)
    return ids, X, y


def save_features(con, ids, coords, k):
    con.executemany("INSERT OR REPLACE INTO feature_vectors VALUES(?,?,?)",
                    [(i, k, np.asarray(c[:k], np.float32).tobytes()) for i, c in zip(ids, coords)])
    con.commit()


def save_prediction(con, image_id, k, pred, dist, correct):
    con.execute("INSERT INTO predictions(image_id,k,predicted_id,distance,correct) VALUES(?,?,?,?,?)",
                (image_id, k, int(pred), float(dist), int(correct)))


def accuracy_by_k(con):
    return con.execute("SELECT k, AVG(correct) FROM predictions GROUP BY k ORDER BY k").fetchall()
