from neo4j import GraphDatabase

# ---- Load Neo4j credentials ----
def load_config():
    config = {}
    with open("config.txt", "r") as f:
        for line in f:
            if "=" in line:
                key, value = line.strip().split("=")
                config[key] = value
    return config

# Load config
config = load_config()
URI = config["URI"]
USERNAME = config["USERNAME"]
PASSWORD = config["PASSWORD"]

# Create driver
driver = GraphDatabase.driver(URI, auth=(USERNAME, PASSWORD))


def run_rule_query():
    # Load the Cypher rule from rule.txt
    with open("rule.txt", "r") as f:
        cypher_query = f.read()

    print("Running rule.txt Cypher query...\n")

    with driver.session() as session:
        result = session.run(cypher_query)

        # Expecting one row with one column
        for record in result:
            print("Passengers with satisfaction score > 3:", record[0])


if __name__ == "__main__":
    run_rule_query()
    driver.close()