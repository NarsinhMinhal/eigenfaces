-- Tiny sample (pixels are placeholder zero blobs). The app loads the real Olivetti data itself.
INSERT INTO persons(person_id,label) VALUES (0,0),(1,1);
INSERT INTO face_images(image_id,person_id,split,pixels) VALUES
 (1,0,'train',zeroblob(16384)),(2,0,'test',zeroblob(16384)),
 (3,1,'train',zeroblob(16384)),(4,1,'test',zeroblob(16384));
INSERT INTO predictions(image_id,k,predicted_id,distance,correct) VALUES
 (2,50,0,4.54,1),(4,50,1,3.90,1);
