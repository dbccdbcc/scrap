-- Table racedates
CREATE TABLE `racedates` (
  `id` int NOT NULL AUTO_INCREMENT,
  `RaceDate` date DEFAULT NULL,
  PRIMARY KEY (`id`)
) ENGINE=InnoDB AUTO_INCREMENT=1517 DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_0900_ai_ci;

-- Table race_results
CREATE TABLE `race_results` (
  `id` int NOT NULL AUTO_INCREMENT,
  `race_date` date DEFAULT NULL,
  `course` varchar(10) DEFAULT NULL,
  `race_no` int DEFAULT NULL,
  `race_info` varchar(255) DEFAULT NULL,
  `pla` varchar(10) DEFAULT NULL,
  `horse_no` varchar(10) DEFAULT NULL,
  `horse` varchar(100) DEFAULT NULL,
  `jockey` varchar(100) DEFAULT NULL,
  `trainer` varchar(100) DEFAULT NULL,
  `act_wt` varchar(10) DEFAULT NULL,
  `declared_wt` varchar(10) DEFAULT NULL,
  `draw_no` varchar(10) DEFAULT NULL,
  `lbw` varchar(10) DEFAULT NULL,
  `running_position` varchar(50) DEFAULT NULL,
  `finish_time` varchar(20) DEFAULT NULL,
  `win_odds` varchar(10) DEFAULT NULL,
  `url` text,
  `raceDateId` int DEFAULT NULL,
  `race_class` varchar(100) DEFAULT NULL,
  `distance` int DEFAULT NULL,
  `surface` varchar(100) DEFAULT NULL,
  `track` varchar(100) DEFAULT NULL,
  `going` varchar(100) DEFAULT NULL,
  PRIMARY KEY (`id`),
  KEY `fk_race_results_raceDateId` (`raceDateId`),
  CONSTRAINT `fk_race_results_raceDateId` FOREIGN KEY (`raceDateId`) REFERENCES `racedates` (`id`) ON DELETE CASCADE ON UPDATE CASCADE
) ENGINE=InnoDB AUTO_INCREMENT=235022 DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_0900_ai_ci;

-- Table future_races
CREATE TABLE `future_races` (
  `id` int NOT NULL AUTO_INCREMENT,
  `race_info` varchar(255) DEFAULT NULL,
  `horse_no` int DEFAULT NULL,
  `horse` varchar(100) DEFAULT NULL,
  `draw_no` int DEFAULT NULL,
  `act_wt` int DEFAULT NULL,
  `jockey` varchar(100) DEFAULT NULL,
  `trainer` varchar(100) DEFAULT NULL,
  `win_odds` float DEFAULT NULL,
  `place_odds` float DEFAULT NULL,
  `race_date` date DEFAULT NULL,
  `course` varchar(50) DEFAULT NULL,
  `race_no` int DEFAULT NULL,
  `race_class` varchar(100) DEFAULT NULL,
  `distance` int DEFAULT NULL,
  `surface` varchar(100) DEFAULT NULL,
  `track` varchar(100) DEFAULT NULL,
  `going` varchar(100) DEFAULT NULL,
  PRIMARY KEY (`id`)
) ENGINE=InnoDB AUTO_INCREMENT=9244 DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_0900_ai_ci;

-- Table race_predictions (model + simulation output)
CREATE TABLE `future_predictions_v4` (
  `id` int NOT NULL,
  `race_date` date DEFAULT NULL,
  `course_raw` varchar(50) DEFAULT NULL,
  `race_no` int DEFAULT NULL,
  `horse_no` int DEFAULT NULL,
  `horse` varchar(100) DEFAULT NULL,
  `jockey` varchar(100) DEFAULT NULL,
  `trainer` varchar(100) DEFAULT NULL,
  `draw_no` int DEFAULT NULL,
  `act_wt` int DEFAULT NULL,
  `distance` int DEFAULT NULL,
  `race_class_raw` varchar(100) DEFAULT NULL,
  `surface_raw` varchar(100) DEFAULT NULL,
  `track_raw` varchar(100) DEFAULT NULL,
  `going_raw` varchar(100) DEFAULT NULL,
  `win_odds` float DEFAULT NULL,
  `place_odds` float DEFAULT NULL,
  `proba_top3` float DEFAULT NULL,
  `pred_top3` tinyint DEFAULT NULL,
  `rank_in_race` int DEFAULT NULL,
  `updated_at` timestamp NOT NULL DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP,
  PRIMARY KEY (`id`)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_0900_ai_ci;
