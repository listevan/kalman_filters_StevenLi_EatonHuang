-- MySQL dump 10.13  Distrib 8.0.43, for Linux (x86_64)
--
-- Host: 34.132.125.80    Database: database
-- ------------------------------------------------------
-- Server version	8.0.41-google

/*!40101 SET @OLD_CHARACTER_SET_CLIENT=@@CHARACTER_SET_CLIENT */;
/*!40101 SET @OLD_CHARACTER_SET_RESULTS=@@CHARACTER_SET_RESULTS */;
/*!40101 SET @OLD_COLLATION_CONNECTION=@@COLLATION_CONNECTION */;
/*!50503 SET NAMES utf8mb4 */;
/*!40103 SET @OLD_TIME_ZONE=@@TIME_ZONE */;
/*!40103 SET TIME_ZONE='+00:00' */;
/*!40014 SET @OLD_UNIQUE_CHECKS=@@UNIQUE_CHECKS, UNIQUE_CHECKS=0 */;
/*!40014 SET @OLD_FOREIGN_KEY_CHECKS=@@FOREIGN_KEY_CHECKS, FOREIGN_KEY_CHECKS=0 */;
/*!40101 SET @OLD_SQL_MODE=@@SQL_MODE, SQL_MODE='NO_AUTO_VALUE_ON_ZERO' */;
/*!40111 SET @OLD_SQL_NOTES=@@SQL_NOTES, SQL_NOTES=0 */;
SET @MYSQLDUMP_TEMP_LOG_BIN = @@SESSION.SQL_LOG_BIN;
SET @@SESSION.SQL_LOG_BIN= 0;

--
-- GTID state at the beginning of the backup 
--

SET @@GLOBAL.GTID_PURGED=/*!80000 '+'*/ 'dd4c09be-b505-11f0-a5c4-42010a400002:1-142';

--
-- Table structure for table `Datapoints`
--

DROP TABLE IF EXISTS `Datapoints`;
/*!40101 SET @saved_cs_client     = @@character_set_client */;
/*!50503 SET character_set_client = utf8mb4 */;
CREATE TABLE `Datapoints` (
  `datapoint_id` int NOT NULL AUTO_INCREMENT,
  `variable_id` int NOT NULL,
  `value` varchar(255) NOT NULL,
  `row_num` int NOT NULL,
  PRIMARY KEY (`datapoint_id`),
  KEY `variable_id` (`variable_id`),
  CONSTRAINT `Datapoints_ibfk_1` FOREIGN KEY (`variable_id`) REFERENCES `Variables` (`variable_id`)
) ENGINE=InnoDB AUTO_INCREMENT=42276709 DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_0900_ai_ci;
/*!40101 SET character_set_client = @saved_cs_client */;

--
-- Table structure for table `Datasets`
--

DROP TABLE IF EXISTS `Datasets`;
/*!40101 SET @saved_cs_client     = @@character_set_client */;
/*!50503 SET character_set_client = utf8mb4 */;
CREATE TABLE `Datasets` (
  `dataset_id` int NOT NULL AUTO_INCREMENT,
  `name` varchar(255) NOT NULL,
  PRIMARY KEY (`dataset_id`),
  KEY `idx_datasets_id` (`dataset_id`)
) ENGINE=InnoDB AUTO_INCREMENT=4 DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_0900_ai_ci;
/*!40101 SET character_set_client = @saved_cs_client */;

--
-- Table structure for table `Queries`
--

DROP TABLE IF EXISTS `Queries`;
/*!40101 SET @saved_cs_client     = @@character_set_client */;
/*!50503 SET character_set_client = utf8mb4 */;
CREATE TABLE `Queries` (
  `query_id` int NOT NULL AUTO_INCREMENT,
  `user_id` int NOT NULL,
  `query_text` text,
  PRIMARY KEY (`query_id`),
  KEY `idx_queries_userid_qid` (`user_id`,`query_id`),
  KEY `idx_queries_qid` (`query_id`),
  KEY `idx_queries_userid_qidv2` (`user_id`,`query_id`),
  KEY `idx_queries_userid_qidv3` (`user_id`,`query_id`),
  KEY `idx_queries_userid_qidv4` (`user_id`,`query_id`),
  KEY `idx_queries_qid_text_v2` (`query_id`,`query_text`(100)),
  KEY `idx_queries_qid_text` (`query_id`,`query_text`(100)),
  CONSTRAINT `Queries_ibfk_1` FOREIGN KEY (`user_id`) REFERENCES `Users` (`user_id`)
) ENGINE=InnoDB AUTO_INCREMENT=401 DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_0900_ai_ci;
/*!40101 SET character_set_client = @saved_cs_client */;

--
-- Table structure for table `QueryVariables`
--

DROP TABLE IF EXISTS `QueryVariables`;
/*!40101 SET @saved_cs_client     = @@character_set_client */;
/*!50503 SET character_set_client = utf8mb4 */;
CREATE TABLE `QueryVariables` (
  `query_id` int NOT NULL,
  `variable_id` int NOT NULL,
  PRIMARY KEY (`query_id`,`variable_id`),
  KEY `idx_qv_varid_qid_v2` (`variable_id`,`query_id`),
  KEY `idx_qv_varid_qid` (`variable_id`,`query_id`),
  KEY `idx_qv_qid_varid` (`query_id`,`variable_id`),
  KEY `idx_qv_varid_only` (`variable_id`),
  CONSTRAINT `QueryVariables_ibfk_2` FOREIGN KEY (`variable_id`) REFERENCES `Variables` (`variable_id`)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_0900_ai_ci;
/*!40101 SET character_set_client = @saved_cs_client */;

--
-- Table structure for table `Users`
--

DROP TABLE IF EXISTS `Users`;
/*!40101 SET @saved_cs_client     = @@character_set_client */;
/*!50503 SET character_set_client = utf8mb4 */;
CREATE TABLE `Users` (
  `user_id` int NOT NULL AUTO_INCREMENT,
  `name` varchar(255) NOT NULL,
  PRIMARY KEY (`user_id`)
) ENGINE=InnoDB AUTO_INCREMENT=21 DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_0900_ai_ci;
/*!40101 SET character_set_client = @saved_cs_client */;

--
-- Table structure for table `Variables`
--

DROP TABLE IF EXISTS `Variables`;
/*!40101 SET @saved_cs_client     = @@character_set_client */;
/*!50503 SET character_set_client = utf8mb4 */;
CREATE TABLE `Variables` (
  `variable_id` int NOT NULL AUTO_INCREMENT,
  `dataset_id` int NOT NULL,
  `name` varchar(255) NOT NULL,
  `description` text,
  PRIMARY KEY (`variable_id`),
  KEY `idx_variables_dataset` (`dataset_id`),
  KEY `idx_variables_name_only` (`name`),
  KEY `idx_variables_vid_name` (`variable_id`,`name`),
  KEY `idx_variables_varid` (`variable_id`),
  KEY `idx_variables_vid_did` (`variable_id`,`dataset_id`),
  KEY `idx_variables_vid_namev2` (`variable_id`,`name`),
  CONSTRAINT `Variables_ibfk_1` FOREIGN KEY (`dataset_id`) REFERENCES `Datasets` (`dataset_id`)
) ENGINE=InnoDB AUTO_INCREMENT=1863 DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_0900_ai_ci;
/*!40101 SET character_set_client = @saved_cs_client */;
SET @@SESSION.SQL_LOG_BIN = @MYSQLDUMP_TEMP_LOG_BIN;
/*!40103 SET TIME_ZONE=@OLD_TIME_ZONE */;

/*!40101 SET SQL_MODE=@OLD_SQL_MODE */;
/*!40014 SET FOREIGN_KEY_CHECKS=@OLD_FOREIGN_KEY_CHECKS */;
/*!40014 SET UNIQUE_CHECKS=@OLD_UNIQUE_CHECKS */;
/*!40101 SET CHARACTER_SET_CLIENT=@OLD_CHARACTER_SET_CLIENT */;
/*!40101 SET CHARACTER_SET_RESULTS=@OLD_CHARACTER_SET_RESULTS */;
/*!40101 SET COLLATION_CONNECTION=@OLD_COLLATION_CONNECTION */;
/*!40111 SET SQL_NOTES=@OLD_SQL_NOTES */;

-- Dump completed on 2025-11-16 22:59:19
