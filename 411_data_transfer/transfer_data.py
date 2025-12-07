import pandas as pd
import mysql.connector
from mysql.connector import Error as db_Error
import io
import sys
from google.cloud import storage

# --- CONFIGURATIONS: EDIT THESE VALUES ---

# 1. Database Connection Details
DB_CONFIG = {
    "host": "34.132.125.80",
    "port": "3306",
    "dbname": "database",
    "user": "411group",
    "password": "gautham@City23"
}

# 2. Google Cloud Storage Details
GCS_BUCKET_NAME = "411g13b1"

# 3. Data Structure Mapping
DATASET_FOLDERS = [
    "census_data",
    "covid_data",
    "gss_data"
]

# 4. Tables with Missing Data
MISSING_DATA_TABLES = [
    "Users",
    "Queries",
    "QueryVariables"
]

# 5. Data Loading Configuration
CHUNK_SIZE = 5000 

# --- END OF CONFIGURATIONS ---


def load_data_to_db():
    """
    Connects to GCS, lists all CSVs in each subfolder, loads 'Variables',
    then transforms the "wide" CSV data into a "long" format for
    insertion into the 'Datapoints' table.
    
    Converts NULL values to empty strings ("").
    """
    
    conn = None
    dataset_ids = {} # To store {folder_name: db_dataset_id}

    try:
        # Initialize Google Cloud Storage client
        print("Initializing Google Cloud Storage client...")
        try:
            storage_client = storage.Client()
            bucket = storage_client.bucket(GCS_BUCKET_NAME)
            print("GCS client initialized.")
        except Exception as gcs_e:
            raise Exception(f"Failed to initialize GCS client. Check credentials. Error: {gcs_e}")

        # Connect to the MySQL database
        print(f"Connecting to database '{DB_CONFIG['dbname']}' on {DB_CONFIG['host']}:{DB_CONFIG['port']}...")
        conn = mysql.connector.connect(
            host=DB_CONFIG["host"],
            port=int(DB_CONFIG["port"]),
            database=DB_CONFIG["dbname"],
            user=DB_CONFIG["user"],
            password=DB_CONFIG["password"]
        )
        print("Connection successful.")

        raise ValueError("test")

        with conn.cursor() as cur:
            # Start a transaction
            conn.start_transaction()
            print("\nStarting transaction.")

            # --- STEP 1: Populate Datasets table ---
            print("Populating 'Datasets' table...")
            for folder_name in DATASET_FOLDERS:
                try:
                    insert_dataset_sql = "INSERT INTO Datasets (name) VALUES (%s)"
                    cur.execute(insert_dataset_sql, (folder_name,))
                    dataset_id = cur.lastrowid
                    dataset_ids[folder_name] = dataset_id
                    print(f"  Created 'Datasets' entry for '{folder_name}' with dataset_id: {dataset_id}")
                except Exception as e:
                    raise Exception(f"Failed to insert dataset '{folder_name}'. Error: {e}")

            # --- STEP 2: Loop through each folder, find all CSVs, and load data ---
            print("\nLoading data and generating 'Variables' for each dataset...")
            for folder_name, dataset_id in dataset_ids.items():
                print(f"\nProcessing dataset: '{folder_name}' (ID: {dataset_id})")
                
                # --- List all CSVs in the dataset folder ---
                prefix = f"{folder_name}/"
                blobs = storage_client.list_blobs(bucket, prefix=prefix)
                
                csv_files_in_folder = []
                for blob in blobs:
                    if blob.name.endswith('.csv'):
                        relative_path = blob.name[len(prefix):]
                        if '/' not in relative_path and relative_path:
                            csv_files_in_folder.append(f"gs://{GCS_BUCKET_NAME}/{blob.name}")

                if not csv_files_in_folder:
                    print(f"  No CSV files found directly in '{prefix}'. Skipping dataset.")
                    continue
                        
                print(f"  Found {len(csv_files_in_folder)} CSV file(s):")
                for f in csv_files_in_folder:
                    print(f"     - {f}")

                # --- Read all CSVs to get union of columns and data ---
                all_column_names = set()
                all_dataframes = [] 
                
                gcs_csv_path = None
                try:
                    for gcs_csv_path in csv_files_in_folder:
                        print(f"    Reading {gcs_csv_path}...")
                        
                        try:
                            df = pd.read_csv(gcs_csv_path)
                        except UnicodeDecodeError:
                            print(f"       UTF-8 failed. Retrying with 'latin-1' encoding...")
                            df = pd.read_csv(gcs_csv_path, encoding='latin-1')
                        
                        if df.empty:
                            print(f"    File {gcs_csv_path} is empty. Skipping.")
                            continue

                        # --- *** MODIFIED SECTION: Skip specific columns *** ---
                        # Check for specific file and column to skip
                        if 'cc-est2024-alldata.csv' in gcs_csv_path:
                            if 'SUMLEV' in df.columns:
                                df = df.drop(columns=['SUMLEV'])
                                print(f"       NOTE: Dropped 'SUMLEV' column from {gcs_csv_path}.")
                        # --- *** END OF MODIFIED SECTION *** ---
                        
                        all_column_names.update(df.columns.tolist())
                        all_dataframes.append((df, gcs_csv_path))
                
                except Exception as file_read_e:
                    err_file = gcs_csv_path if gcs_csv_path else "UNKNOWN FILE"
                    raise Exception(f"ERROR reading file {err_file}. Details: {file_read_e}")

                if not all_dataframes:
                    print("  All found CSV files were empty. Skipping dataset.")
                    continue

                # --- Generate and Load Variables from UNION of columns ---
                var_table = "Variables"
                print(f"    Generating '{var_table}' entries from union of all columns...")
                
                variable_names = sorted(list(all_column_names))
                
                variables_data = []
                for col_name in variable_names:
                    variables_data.append((
                        dataset_id,
                        col_name,
                        col_name
                    ))

                try:
                    cols_var = ['dataset_id', 'name', 'description']
                    cols_var_sql = ', '.join(cols_var)
                    placeholders_var = ', '.join(['%s'] * len(cols_var))
                    insert_var_sql = f"INSERT INTO {var_table} ({cols_var_sql}) VALUES ({placeholders_var})"
                    
                    cur.executemany(insert_var_sql, variables_data)
                    print(f"    Successfully loaded {len(variables_data)} rows into '{var_table}'. DB will auto-generate IDs.")
                except Exception as var_e:
                    raise Exception(f"ERROR loading data into 'Variables' table. Details: {var_e}")


                # --- Fetch variable_id map ---
                print(f"    Fetching variable_id mapping for dataset_id {dataset_id}...")
                variable_map = {} # To map {'column_name': variable_id}
                cur.execute("SELECT variable_id, name FROM Variables WHERE dataset_id = %s", (dataset_id,))
                for var_id, name in cur.fetchall():
                    variable_map[name] = var_id
                print(f"    Found {len(variable_map)} variables.")

                # --- Load Datapoints by transforming data ---
                dp_table = "Datapoints"
                total_rows_loaded = 0
                
                print(f"    Transforming and loading data into '{dp_table}' (in chunks of {CHUNK_SIZE})...")
                
                # --- *** MODIFIED SECTION: Added row_num to SQL *** ---
                insert_dp_sql = f"INSERT INTO {dp_table} (variable_id, value, row_num) VALUES (%s, %s, %s)"
                # --- *** END OF MODIFIED SECTION *** ---
                
                all_datapoints_tuples = []
                
                for df, gcs_path in all_dataframes:
                    try:
                        print(f"       Transforming {gcs_path}...")
                        
                        # --- *** MODIFIED SECTION: Handle row_num and melt *** ---
                        
                        # 1. Add row_num by resetting the index
                        # We use the df's 0-based index as the 'row_num'
                        df_with_row = df.reset_index().rename(columns={'index': 'row_num'})
                        
                        # 2. Unpivot, keeping 'row_num' as an ID variable
                        df_melted = df_with_row.melt(id_vars=['row_num'], var_name='name', value_name='value')
                        
                        # 3. Map names to IDs
                        df_melted['variable_id'] = df_melted['name'].map(variable_map)
                        
                        # 4. Drop rows that didn't map (e.g., columns skipped like 'SUMLEV')
                        #    and select the final columns
                        df_final = df_melted.dropna(subset=['variable_id'])[['variable_id', 'value', 'row_num']]
                        
                        # 5. Handle NULLs: fill with empty string ""
                        df_final['value'] = df_final['value'].fillna("")
                        
                        # 6. Convert all values to strings for insertion
                        df_final['value'] = df_final['value'].astype(str)
                        
                        # --- *** END OF MODIFIED SECTION *** ---

                        # 7. Add these tuples to the main list
                        # itertuples will now create (variable_id, value, row_num) tuples
                        all_datapoints_tuples.extend([tuple(row) for row in df_final.itertuples(index=False)])

                    except Exception as file_e:
                        raise Exception(f"ERROR transforming data from '{gcs_path}'. Details: {file_e}")
                
                print(f"    Total values to insert: {len(all_datapoints_tuples)}. Inserting in chunks...")
                
                # Insert the prepared tuples in chunks
                try:
                    for i in range(0, len(all_datapoints_tuples), CHUNK_SIZE):
                        chunk_data = all_datapoints_tuples[i : i + CHUNK_SIZE]
                        cur.executemany(insert_dp_sql, chunk_data)
                        print(f"           ... loaded chunk {i // CHUNK_SIZE + 1} ({len(chunk_data)} rows)")
                        total_rows_loaded += len(chunk_data)
                except Exception as e:
                    raise Exception(f"ERROR during bulk insert into '{dp_table}'. Details: {e}")

                print(f"  Finished dataset '{folder_name}'. Total rows loaded into '{dp_table}': {total_rows_loaded}")


            # --- STEP 3: Commit ---
            print("\nAll files processed successfully. Committing transaction...")
            conn.commit()
            print("Transaction committed.")
            
            # --- STEP 4: Report on Missing Data ---
            print("\n--- Missing Data Reminder ---")
            print("The following tables from your schema were not loaded because no corresponding data was found in the bucket structure:")
            for table in MISSING_DATA_TABLES:
                print(f"  - {table}")
            print("\nTo load data for these, you will need to create CSV files (e.g., 'users.csv', 'queries.csv') and update this script to load them.")
            print("---------------------------------")


    except db_Error as db_e:
        print(f"\n*** DATABASE ERROR ***")
        print(f"Error details: {db_e}")
        if conn:
            conn.rollback()
            print("Transaction rolled back.")
            
    except Exception as e:
        print(f"\n*** AN ERROR OCCURRED ***")
        print(f"Error details: {e}")
        if conn:
            conn.rollback()
            print("Transaction rolled back. No data was committed.")
            
    finally:
        if conn:
            conn.close()
            print("\nDatabase connection closed.")

if __name__ == "__main__":
    if DB_CONFIG["host"] == "your_db_host":
        print("ERROR: Please edit the 'DB_CONFIG' section at the top of the script")
        print("with your database connection details before running.")
        sys.exit(1)
        
    load_data_to_db()
