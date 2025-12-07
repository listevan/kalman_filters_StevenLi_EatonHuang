import mysql.connector
from mysql.connector import Error
from faker import Faker
import random
import sys

# --- DATABASE CONFIGURATION (as provided) ---
# WARNING: Hardcoding credentials is not recommended for production.
# Use environment variables or a secure config file instead.
DB_CONFIG = {
    "host": "34.132.125.80",
    "port": "3306",
    "dbname": "database",
    "user": "411group",
    "password": "gautham@City23"
}

# --- DATA GENERATION SETTINGS ---
NUM_USERS = 20
NUM_QUERIES_PER_USER = 20
NUM_VARS_PER_QUERY = 3

def populate_users_and_queries():
    """
    Connects to the database and populates only the User, Queries,
    and QueryVars tables.
    
    This script ASSUMES that the 'Variable' table already has
    at least NUM_VARS_PER_QUERY (3) entries to draw from.
    """
    
    fake = Faker()
    conn = None
    cursor = None
    
    # Store fetched IDs
    existing_variable_ids = []
    generated_user_ids = []

    try:
        conn = mysql.connector.connect(
            host=DB_CONFIG["host"],
            port=int(DB_CONFIG["port"]),
            database=DB_CONFIG["dbname"],
            user=DB_CONFIG["user"],
            password=DB_CONFIG["password"]
        )
        cursor = conn.cursor()
        print("Successfully connected to the database.")

        # 1. Fetch existing Variable IDs
        print("Fetching existing variable IDs from 'Variable' table...")
        cursor.execute("SELECT variable_id FROM Variables")
        results = cursor.fetchall()
        
        if not results:
            print("Error: 'Variable' table is empty. Cannot create QueryVars.")
            print("Please populate the 'Variable' table first.")
            return

        existing_variable_ids = [row[0] for row in results]
        
        if len(existing_variable_ids) < NUM_VARS_PER_QUERY:
            print(f"Error: Not enough variables in 'Variable' table.")
            print(f"Found {len(existing_variable_ids)}, but need at least {NUM_VARS_PER_QUERY}.")
            return
            
        print(f"Found {len(existing_variable_ids)} existing variables to use.")

        # 2. Populate User
        print(f"Inserting {NUM_USERS} users...")
        for _ in range(NUM_USERS):
            user_name = fake.name()
            cursor.execute("INSERT INTO Users (name) VALUES (%s)", (user_name,))
            generated_user_ids.append(cursor.lastrowid)
        print("Users inserted.")

        # 3. Populate Queries (and 4. QueryVars nested within)
        print(f"Inserting {NUM_QUERIES_PER_USER} queries for each user...")
        
        total_queries = 0
        total_query_vars = 0
        for user_id in generated_user_ids:
            for _ in range(NUM_QUERIES_PER_USER):
                # Insert the query
                query_text = fake.sentence(nb_words=8) + "?"
                cursor.execute(
                    "INSERT INTO Queries (user_id, query_text) VALUES (%s, %s)",
                    (user_id, query_text)
                )
                query_id = cursor.lastrowid
                total_queries += 1
                
                # 4. Populate QueryVars for this query
                # Select 3 unique random variables from the pool
                chosen_variable_ids = random.sample(existing_variable_ids, NUM_VARS_PER_QUERY)
                for var_id in chosen_variable_ids:
                    cursor.execute(
                        "INSERT INTO QueryVariables (query_id, variable_id) VALUES (%s, %s)",
                        (query_id, var_id)
                    )
                    total_query_vars += 1

        print(f"Queries inserted: {total_queries}")
        print(f"Query variables inserted: {total_query_vars}")

        # Commit all transactions
        conn.commit()
        print("\n--- Success! User, Queries, and QueryVars data has been committed. ---")

    except Error as e:
        print(f"Error connecting to or interacting with MySQL: {e}")
        if conn:
            conn.rollback() # Roll back changes on error
            print("Transaction rolled back.")
            
    finally:
        if cursor:
            cursor.close()
        if conn and conn.is_connected():
            conn.close()
            print("MySQL connection closed.")

if __name__ == "__main__":
    populate_users_and_queries()
