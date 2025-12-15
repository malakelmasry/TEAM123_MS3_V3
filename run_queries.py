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

driver = GraphDatabase.driver(URI, auth=(USERNAME, PASSWORD))


# ---- Read and parse queries from file ----
def load_queries():
    queries = {}
    current_title = None
    current_query_lines = []

    with open("queries.txt", "r", encoding="utf-8") as f:
        for line in f:
            stripped = line.strip()

            # New query begins
            if stripped.startswith("# Query"):
                # Save previous query if it exists
                if current_title and current_query_lines:
                    queries[current_title] = "\n".join(current_query_lines)
                # Start a new query
                current_title = stripped.lstrip("# ").strip()
                current_query_lines = []
            else:
                if stripped != "":
                    current_query_lines.append(line.rstrip())

        # Save last query
        if current_title and current_query_lines:
            queries[current_title] = "\n".join(current_query_lines)

    return queries


# ---- Run and print results ----
def run_queries():
    queries = load_queries()

    with driver.session() as session:
        for title, query in queries.items():
            print(f"\n===================== {title} =====================")
            print(query)  # optional: print the query text

            results = session.run(query)

            for record in results:
                print(dict(record))


if __name__ == "__main__":
    run_queries()
