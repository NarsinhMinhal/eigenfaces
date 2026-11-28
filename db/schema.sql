CREATE TABLE IF NOT EXISTS persons (
    person_id INTEGER PRIMARY KEY,
    label     INTEGER UNIQUE NOT NULL
);
CREATE TABLE IF NOT EXISTS face_images (
    image_id  INTEGER PRIMARY KEY,
    person_id INTEGER NOT NULL REFERENCES persons(person_id),
    split     TEXT NOT NULL CHECK (split IN ('train','test')),
    pixels    BLOB NOT NULL            -- 4096 float32, 64x64 flattened
);
CREATE TABLE IF NOT EXISTS feature_vectors (
    image_id  INTEGER NOT NULL REFERENCES face_images(image_id),
    k         INTEGER NOT NULL,
    coords    BLOB NOT NULL,           -- k float32 coordinates
    PRIMARY KEY (image_id, k)
);
CREATE TABLE IF NOT EXISTS predictions (
    pred_id      INTEGER PRIMARY KEY AUTOINCREMENT,
    image_id     INTEGER NOT NULL REFERENCES face_images(image_id),
    k            INTEGER NOT NULL,
    predicted_id INTEGER NOT NULL REFERENCES persons(person_id),
    distance     REAL NOT NULL,
    correct      INTEGER NOT NULL
);
