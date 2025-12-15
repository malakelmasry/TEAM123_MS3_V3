import csv
from neo4j import GraphDatabase

# Load config 
def load_config():
    config = {}
    with open("config.txt", "r") as f:
        for line in f:
            key, value = line.strip().split("=")
            config[key] = value
    return config

config = load_config()

URI = config["URI"]
USERNAME = config["USERNAME"]
PASSWORD = config["PASSWORD"]

driver = GraphDatabase.driver(URI, auth=(USERNAME, PASSWORD))

# Cypher query for inserting a single row
cypher_query = """
MERGE (passenger:Passenger {record_locator: $record_locator})
    ON CREATE SET
        passenger.loyalty_program_level = $loyalty_program_level,
        passenger.generation = $generation

MERGE (journey:Journey {feedback_ID: $feedback_ID})
    ON CREATE SET
        journey.food_satisfaction_score = $food_satisfaction_score,
        journey.arrival_delay_minutes = $arrival_delay_minutes,
        journey.actual_flown_miles = $actual_flown_miles,
        journey.number_of_legs = $number_of_legs,
        journey.passenger_class = $passenger_class

// CREATE instead of MERGE for Flight - each journey has its own flight instance
CREATE (flight:Flight {
    flight_number: $flight_number,
    fleet_type_description: $fleet_type_description
})

MERGE (origin:Airport {station_code: $origin_station_code})
MERGE (destination:Airport {station_code: $destination_station_code})

MERGE (passenger)-[:TOOK]->(journey)
MERGE (journey)-[:ON]->(flight)
MERGE (flight)-[:DEPARTS_FROM]->(origin)
MERGE (flight)-[:ARRIVES_AT]->(destination);
"""

# Insert rows 
def create_kg():
    with driver.session() as session:
        with open("Airline_surveys_sample.csv", "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                # convert integer fields safely
                params = {
                    "record_locator": row["record_locator"],
                    "loyalty_program_level": row["loyalty_program_level"],
                    "generation": row["generation"],
                    "feedback_ID": row["feedback_ID"],
                    "food_satisfaction_score": int(row["food_satisfaction_score"]),
                    "arrival_delay_minutes": int(row["arrival_delay_minutes"]),
                    "actual_flown_miles": int(row["actual_flown_miles"]),
                    "number_of_legs": int(row["number_of_legs"]),
                    "passenger_class": row["passenger_class"],
                    "flight_number": row["flight_number"],
                    "fleet_type_description": row["fleet_type_description"],
                    "origin_station_code": row["origin_station_code"],
                    "destination_station_code": row["destination_station_code"]
                }

                session.run(cypher_query, params)

    print("Knowledge graph created!")

if __name__ == "__main__":
    create_kg()