from jax_forge.lib.press_info import PressInfo
from jax_forge.utils.common import get_jaxforge_root, get_project_mesh_dict
import sqlite3
import glob
import json
import datetime
import os
import shutil
import datetime
import datetime
import os
import shutil
import datetime


class DBMS:
    """
    Database Management System for handling SQLite database connections and operations.
    
    This class provides database management functionality with different behavior for 
    developers and end users:
    
    For developers:
    - Allows explicit control over database location through db_path parameter
    - Provides 'new' flag to create fresh database files for testing
    - Prevents accidental overwriting of existing databases unless explicitly requested
    
    For end users:
    - Automatically finds or creates a database in the standard location
    - Creates a new database on first run if none exists
    - Connects to the existing database on subsequent runs
    
    Parameters:
    -----------
    db_path : str or Path, optional
        Explicit path to the database file. If None, uses default location.
    database_name : str, default="database"
        Name of the database when using default paths.
    new : bool, optional
        If True, creates a new empty database regardless of whether one already exists.
        If False/None and db_path is provided, raises an error if the path doesn't exist.
    
    Raises:
    -------
    FileNotFoundError
        When db_path is specified, new=False, and the database file doesn't exist.
    """
    def __init__(self, db_path=None, database_name="database", new=None):

        self._db_path = db_path
        self._database_name = database_name
        
    """
    Database Management System for handling SQLite database connections and operations.
    
    This class provides database management functionality with different behavior for 
    developers and end users:
    
    For developers:
    - Allows explicit control over database location through db_path parameter
    - Provides 'new' flag to create fresh database files for testing
    - Prevents accidental overwriting of existing databases unless explicitly requested
    
    For end users:
    - Automatically finds or creates a database in the standard location
    - Creates a new database on first run if none exists
    - Connects to the existing database on subsequent runs
    
    Parameters:
    -----------
    db_path : str or Path, optional
        Explicit path to the database file. If None, uses default location.
    database_name : str, default="database"
        Name of the database when using default paths.
    new : bool, optional
        If True, creates a new empty database regardless of whether one already exists.
        If False/None and db_path is provided, raises an error if the path doesn't exist.
    
    Raises:
    -------
    FileNotFoundError
        When db_path is specified, new=False, and the database file doesn't exist.
    """
    def __init__(self, db_path=None, database_name="database", new=None):

        self._db_path = db_path
        self._database_name = database_name
        
        if db_path is not None:
            if new:
                self._create_empty_database()
            else:
                if os.path.exists(self._db_path):
                    self.current_series = None
                    self.conn = sqlite3.connect(db_path, check_same_thread=True)
                else:
                    raise FileNotFoundError(f"Database file not found: {self._db_path} \n \
                    If you are creating a new database set the \"new\" flag to True when creating the DBMS class")
        else:
            # Set the default path when db_path is None
            self._db_path = get_jaxforge_root() / "data_storage/database.db"
            
            if new or not self._db_path.exists():
                self._create_empty_database()
            else:
                self.current_series = None
                self.conn = sqlite3.connect(self._db_path, check_same_thread=False)
            # Set the default path when db_path is None
            self._db_path = get_jaxforge_root() / "data_storage/database.db"
            
            if new or not self._db_path.exists():
                self._create_empty_database()
            else:
                self.current_series = None
                self.conn = sqlite3.connect(self._db_path, check_same_thread=False)

    def __del__(self):
        self.close()
        self.close()
        print("Database connection closed.")

    def _create_empty_database(self):
        """
        Creates a new empty database with all the required tables and schema.
        Checks if the database file already exists before proceeding.
        Includes fields for player identification and timestamps.
        """
        import os
        
        assert(self._db_path is not None), "Database path must be specified"
        
        # Check if the database file already exists
        if os.path.exists(self._db_path):
            raise FileExistsError(f"Database file already exists at {self._db_path}. \
                                  Aborting to prevent overwriting existing data.\
                                  If you want to continue writing to this database set the \"new\" \
                                  flag to False when creating the DBMS Class")
        
        # Ensure the directory exists
        db_dir = os.path.dirname(self._db_path)
        if db_dir and not os.path.exists(db_dir):
            os.makedirs(db_dir)
        
        # Create a new connection to the database file
        self.conn = sqlite3.connect(self._db_path, check_same_thread=False)

        # Create tables
        with self.conn:
            # Create part_series table
            self.conn.execute('''
                CREATE TABLE IF NOT EXISTS "part_series" (
                    "id" TEXT PRIMARY KEY,
                    "start_mesh" TEXT,
                    "target_mesh_id" INTEGER,
                    "fine_flag" INTEGER,
                    "weak_flag" INTEGER,
                    "player_id" TEXT,
                    "player_type" TEXT,
                    "time_start" TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
            ''')
            
            # Create target_meshes table
            self.conn.execute('''
                CREATE TABLE IF NOT EXISTS "mesh_library" (
                    "mesh_id" INTEGER PRIMARY KEY,
                    "mesh_name" TEXT,
                    "mesh_definition" TEXT
                )
            ''')

            # Create press_info table
            self.conn.execute('''
                CREATE TABLE IF NOT EXISTS "press_info" (
                    "id" INTEGER PRIMARY KEY,
                    "press_name" TEXT,
                    "width" REAL,
                    "height" REAL,
                    "direction" TEXT
                )
            ''')
            
            # Create strike table
            self.conn.execute('''
                CREATE TABLE IF NOT EXISTS "strike" (
                    "step_number" INTEGER,
                    "position" TEXT,
                    "rotation" TEXT,
                    "result" TEXT,
                    "series_id" TEXT,
                    "press_id" INTEGER,
                    "temperatures" TEXT,
                    "score" FlOAT,
                    "score_type" TEXT,
                    CONSTRAINT "strike_part_series_id_fk" FOREIGN KEY ("series_id") REFERENCES "part_series" ("id")
                )
            ''')

            # Create heating table
            self.conn.execute('''
                CREATE TABLE IF NOT EXISTS "heating" (
                    "step_number" INTEGER,
                    "position" TEXT,
                    "power" TEXT,
                    "duration" TEXT,
                    "temperatures" TEXT,
                    "series_id" TEXT
                )
            ''')
            
            default_mesh_dict = get_project_mesh_dict()
            default_meshes = [(mesh_data["mesh_id"], mesh_name, 
                            json.dumps(json.load((open(mesh_data["json_path"])))))
                            for mesh_name, mesh_data in default_mesh_dict.items()
                            ]
            self.conn.executemany("INSERT INTO mesh_library (mesh_id, mesh_name, mesh_definition) VALUES (?, ?, ?)",
                                  default_meshes)
            
            # Populate press_info table with default press tools
            default_presses = [
                (0, "Big Hammer Y", 1.0, 1.0, "[0,1,0]"),
                (1, "Small Hammer Y", 0.5, 1.0, "[0,1,0]"),
                (2, "XL Hammer Y", 1.0, 3.0, "[0,1,0]")
            ]
        
            self.conn.executemany(
                "INSERT INTO press_info (id, press_name, width, height, direction) VALUES (?, ?, ?, ?, ?)",
                default_presses
            )
            
            print(f"Empty database created at {self._db_path}")
        
        # Initialize default attributes
        self.current_series = None
        self.current_step = 0

    def create_backup(self, backup_path=None, timestamp=True):
        """
        Creates a copy of the current database and saves it to a specified file path.
        
        :param backup_path: Path where the backup will be stored. If None, creates a backup 
                        in the same directory as the original with a timestamp.
        :param timestamp: Whether to include a timestamp in the backup filename.
        :return: Path to the backup file
        """
        self.ensure_connection()
        # Create backup filename with timestamp if requested
        if backup_path is None:
            directory = os.path.dirname(self._db_path)
            filename = os.path.basename(self._db_path)
            name, ext = os.path.splitext(filename)
            
            if timestamp:
                timestamp_str = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
                backup_filename = f"{name}_backup_{timestamp_str}{ext}"
            else:
                backup_filename = f"{name}_backup{ext}"
                
            backup_path = os.path.join(directory, backup_filename)
        
        # Ensure the backup directory exists
        backup_dir = os.path.dirname(backup_path)
        if backup_dir and not os.path.exists(backup_dir):
            os.makedirs(backup_dir)
        
        # create backup connection and commit pending transactions
        backup_conn = sqlite3.connect(backup_path)
        self.conn.commit()
        
        try:
            with backup_conn:
                self.conn.backup(backup_conn)
            print(f"Database backup created successfully: {backup_path}")
            return backup_path
        except sqlite3.Error as e:
            # If backup API fails, fall back to file copy method
            print(f"Backup API failed: {e}. Falling back to file copy method.")
            backup_conn.close()
            
            # Close connection to ensure all writes are flushed to disk
            temp_conn = self.conn
            self.conn.close()
            
            try:
                # Use file copy as fallback
                shutil.copy2(self._db_path, backup_path)
                print(f"Database backup created successfully (file copy): {backup_path}")
                
                # Reopen the connection
                self.conn = sqlite3.connect(self._db_path, check_same_thread=False)
                return backup_path
            except Exception as e:
                # Restore the connection and raise the error
                self.conn = temp_conn
                raise e
        finally:
            if backup_conn:
                backup_conn.close()

    def get_mesh(self) -> "dict[str,object]":
        """
        Returns the most recent mesh definition from the database

        :return: JSON result from the last strike.
        """
        # Get mesh data from the database
        if self.current_series is None:
            print("No series started")
            return
        query = (
            f'SELECT start_mesh FROM part_series WHERE id = "{self.current_series}"'
            if self.current_step == 0
            else f'SELECT result FROM strike WHERE series_id = "{self.current_series}" \
                AND step_number = {self.current_step}'
        )
        with self.conn.cursor() as cur:
            cur.execute(query)
            mesh = cur.fetchone()
            return mesh[0]

    def get_target_mesh(self, mesh_id: int) -> "dict[str,object]":
        """
        Retuns the JSON deinition of the target mesh

        :param [mesh_id]: The id referencing the mesh in the database
        :reuturn: JSON definition of target mesh, represents obj
        """
        print("getting target mesh with mesh_id ", mesh_id)
        print("getting target mesh with mesh_id ", mesh_id)
        # Get mesh data from the database
        query = f"SELECT mesh_definition FROM mesh_library WHERE mesh_id = {mesh_id}"
        query = f"SELECT mesh_definition FROM mesh_library WHERE mesh_id = {mesh_id}"
        cur = self.conn.cursor()
        cur.execute(query)
        mesh = cur.fetchone()
        return mesh[0]

    def get_presses(self, press_id: int) -> "PressInfo":

        self.ensure_connection()

        self.ensure_connection()
        # Get hammer data from the database
        query = f"SELECT * FROM press_info WHERE id = {press_id}"
        cur = self.conn.cursor()
        cur.execute(query)
        press = cur.fetchone()

        press = PressInfo(press[1], press[2], press[3], json.loads(press[4]))
        return press


    def record_strike(

    def record_strike(
        self,
        position: "list[int]",
        rotation: "list[int]",
        result: "dict[str,object]",
        press_id: int,
        temperatures=None,
        temperatures=None,
        current_series=None,
        current_step=None,
        score: int=0,
        score_type: str=""

        score: int=0,
        score_type: str=""

    ) -> bool:
        """
        Records a simulation hit to the database

        :param [position]: array [x,y,z] representing the translation applied
        :param [rotation]: array [x,y,z,w] representing the quaternion applied
        :param [result]: the resulting array from the strike
        :param [press_id]: the id correcsponding to the definition of the press in the database
        :param [current_series]: OPTIONAL, id will be storted in the DBMS object
        :param [current_step]: OPTIONAL,  id will be storted in the DBMS object
        """
        if current_series is None:
            current_series = self.current_series
            current_step = self.current_step
        
        query = """
            INSERT INTO strike
            (position, rotation, result, temperatures,
            step_number, series_id, press_id, score, score_type)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """
        params = (json.dumps(position), json.dumps(rotation), json.dumps(result),
                  json.dumps(temperatures), current_step, current_series, 
                  press_id, score, score_type)
        cur = self.conn.cursor()
        cur.execute(query,params)
        self.conn.commit()
        self.current_step += 1
        return True
    
    def record_heating(
        self,
        position: "list[int]",
        power: int,
        duration: int,
        temperatures: "dict[str,object]",
        current_series=None,
        current_step=None
    ) -> bool:
        """
        Records a heating simulation to the database

        :param [position]: array [x,y,z] representing the translation applied
        :param power: integer representing the power setting of the induction coil
        :param duration: integer representing the time in seconds in the induction coil
        :param [temperature_result]: the resulting temperature array
        :param [press_id]: the id correcsponding to the definition of the press in the database
        :param [current_series]: OPTIONAL, id will be stored in the DBMS object
        :param [current_step]: OPTIONAL,  id will be stored in the DBMS object
        """
        if current_series is None:
            # self.current_step += 1  # Do not incrememet step number - wait for the hit
            current_series = self.current_series
            current_step = self.current_step
        
        query = """
            INSERT INTO strike
            (position, rotation, result, temperatures,
            step_number, series_id, press_id, score, score_type)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """
        params = (json.dumps(position), json.dumps(rotation), json.dumps(result),
                  json.dumps(temperatures), current_step, current_series, 
                  press_id, score, score_type)
        cur = self.conn.cursor()
        cur.execute(query,params)
        self.conn.commit()
        self.current_step += 1
        return True
    
    def record_heating(
        self,
        position: "list[int]",
        power: int,
        duration: int,
        temperatures: "dict[str,object]",
        current_series=None,
        current_step=None
    ) -> bool:
        """
        Records a heating simulation to the database

        :param [position]: array [x,y,z] representing the translation applied
        :param power: integer representing the power setting of the induction coil
        :param duration: integer representing the time in seconds in the induction coil
        :param [temperature_result]: the resulting temperature array
        :param [press_id]: the id correcsponding to the definition of the press in the database
        :param [current_series]: OPTIONAL, id will be stored in the DBMS object
        :param [current_step]: OPTIONAL,  id will be stored in the DBMS object
        """
        if current_series is None:
            # self.current_step += 1  # Do not incrememet step number - wait for the hit
            current_series = self.current_series
            current_step = self.current_step
        
        query = """
            INSERT INTO heating
            (position, power, duration, temperatures, series_id, step_number)
            VALUES (?, ?, ?, ?, ?, ?)
        """
        params = (json.dumps(position), power, duration,
                   json.dumps(temperatures), current_series, current_step)
        
        
        query = """
            INSERT INTO heating
            (position, power, duration, temperatures, series_id, step_number)
            VALUES (?, ?, ?, ?, ?, ?)
        """
        params = (json.dumps(position), power, duration,
                   json.dumps(temperatures), current_series, current_step)
        
        cur = self.conn.cursor()
        cur.execute(query,params)
        cur.execute(query,params)
        self.conn.commit()
        return True

    def start_series(self, series_id: str, start_mesh: dict, target_mesh_id: int, 
                    player_id: str = None, player_type: str = "HMN") -> bool:
    def start_series(self, series_id: str, start_mesh: dict, target_mesh_id: int, 
                    player_id: str = None, player_type: str = "HMN") -> bool:
        """
        Creates a new series in the database.
        All strikes will be associated with this series until start_series or swap_series is called
        
        :param series_id: A GUID (UUIDv4) that uniquely identified this series
        :param start_mesh: JSON representation of the starting mesh
        :param target_mesh_id: Target Id as an integer of the target mesh
        :param player_id: Identifier for the player (human or RL agent)
        :param player_type: Type of player ("HMN" for human, "RL" for RL agent)
        :return: True if a new series was created, False if existing series was used
        """

        # Validate required parameters
        assert player_id is not None, "player_id must be provided"
        assert player_type in ["HMN", "SIM","RL"], "player_type must be either 'HMN', 'SIM', or 'RL'"
        
        # Check if series exists
        query = "SELECT count(*) FROM part_series WHERE id = ?"
        
        :param series_id: A GUID (UUIDv4) that uniquely identified this series
        :param start_mesh: JSON representation of the starting mesh
        :param target_mesh_id: Target Id as an integer of the target mesh
        :param player_id: Identifier for the player (human or RL agent)
        :param player_type: Type of player ("HMN" for human, "RL" for RL agent)
        :return: True if a new series was created, False if existing series was used
        """

        # Validate required parameters
        assert player_id is not None, "player_id must be provided"
        assert player_type in ["HMN", "SIM","RL"], "player_type must be either 'HMN', 'SIM', or 'RL'"
        
        # Check if series exists
        query = "SELECT count(*) FROM part_series WHERE id = ?"
        cur = self.conn.cursor()
        cur.execute(query, (series_id,))
        cur.execute(query, (series_id,))
        if cur.fetchone()[0] > 0:
            self.swap_series(series_id)
            self.swap_series(series_id)
            return False
        
        # Set current series and reset step counter
        self.current_series = series_id
        self.current_step = 1
        
        # Convert start_mesh to JSON string if it's a dict
        start_mesh_json = json.dumps(start_mesh) if isinstance(start_mesh, dict) else start_mesh
        target_mesh_json = json.dumps(target_mesh_id) if isinstance(target_mesh_id, int) else target_mesh_id

        
        timestamp = datetime.datetime.now().isoformat()
        query = """
            INSERT INTO part_series 
            (id, start_mesh, target_mesh_id, player_id, player_type, time_start) 
            VALUES (?, ?, ?, ?, ?, ?)
        """
        params = (series_id, start_mesh_json, target_mesh_json, player_id, player_type, timestamp)
        
        # Execute and commit
        
        # Set current series and reset step counter
        self.current_series = series_id
        self.current_step = 1
        
        # Convert start_mesh to JSON string if it's a dict
        start_mesh_json = json.dumps(start_mesh) if isinstance(start_mesh, dict) else start_mesh
        target_mesh_json = json.dumps(target_mesh_id) if isinstance(target_mesh_id, int) else target_mesh_id

        
        timestamp = datetime.datetime.now().isoformat()
        query = """
            INSERT INTO part_series 
            (id, start_mesh, target_mesh_id, player_id, player_type, time_start) 
            VALUES (?, ?, ?, ?, ?, ?)
        """
        params = (series_id, start_mesh_json, target_mesh_json, player_id, player_type, timestamp)
        
        # Execute and commit
        cur = self.conn.cursor()
        cur.execute(query, params)
        cur.execute(query, params)
        self.conn.commit()
        
        
        return True
    #NOTE - as far as I can tell this is never used - can we delete it?
    #NOTE - as far as I can tell this is never used - can we delete it?
    def end_series(self, score: float) -> bool:
        """
        Method to end series and post score

        :param [score]: Value to update score field in database for this current series
        """
        # Record the end of a series in the database
        query = f"UPDATE part_series SET score = {score} WHERE id = '{self.current_series}'"
        cur = self.conn.cursor()
        cur.execute(query)
        self.conn.commit()
        return True

    def undo_strike(self) -> dict:
        """
        Removed the last strike from the database and returns new base mesh. If there are no hits,
        starting mesh will be returned, otherwise it will be the resulting mesh from previous strike

        :return: Dictionary representation of new mesh to use
        """
        # Undo the last strike in the database
        query = f"DELETE FROM strike WHERE series_id = '{self.current_series}' \
            AND step_number = {self.current_step}"
        cur = self.conn.cursor()
        cur.execute(query)
        self.conn.commit()
        # return mesh from before the last strike
        self.current_step -= 1
        if self.current_step < 1:
            query = f"SELECT start_mesh FROM part_series WHERE id = '{self.current_series}'"
        else:
            query = f"SELECT result FROM strike WHERE series_id = '{self.current_series}' \
                AND step_number = {self.current_step}"
        cur = self.conn.cursor()
        cur.execute(query)
        mesh = cur.fetchone()
        return mesh[0]

    def swap_series(self, series_id: str):
        """
        Changes active series

        :param [series_id]: The id of the series you want to switch to:
        :return: JSON representation of most recent mesh from new series
        """
        # Swap to a different series
        print("swapping to series ", series_id)
        self.current_series = series_id
        # Get the current step
        query = f"SELECT count(*) FROM strike WHERE series_id = '{self.current_series}'"
        cur = self.conn.cursor()
        cur.execute(query)
        self.current_step = cur.fetchone()[0]

    
    def get_series_info(self, id: str):
        """
        Returns the data associated with the series as a dictionary
        where keys are column names and values are query results
        """
        self.ensure_connection()
        query = f"SELECT * FROM part_series WHERE id = '{id}'"
        cur = self.conn.cursor()
        cur.execute(query)
        
        # Get column names from cursor description
        column_names = [desc[0] for desc in cur.description]
        
        # Fetch the result
        result = cur.fetchone()  # Assuming id is unique and returns only one row
        
        # If no result was found, return None
        if result is None:
            return None
        
        # Create a dictionary using column names as keys
        result_dict = dict(zip(column_names, result))
        
        return result_dict

    def pass_strike_series(self, id: str) -> "list[dict[str,object]]":
        """
        Returns all strikes associated with series

        :param [id]: The id of the series you want to retrieve
        :return: list of dictionaries where each in list represents a strike
        """
        
        self.ensure_connection()
        # Get all series
        if(id != ""):
            query = f"SELECT result, position, rotation, press_id FROM strike WHERE \
                series_id = '{id}' ORDER BY step_number"
        else:
            query = f"SELECT result, position, rotation, press_id FROM strike ORDER BY step_number"
        cur = self.conn.cursor()
        cur.execute(query)
        result = cur.fetchall()
        series = []
        for strike in result:

            step = {
                # JSON requires double quotes
                # db will sometimes save as single quotes causing code to crash
                "result": str(strike[0].replace("'", '"')),
                "translation": list(map(float, json.loads(strike[1]))),
                "rotation": list(map(float, json.loads(strike[2]))),
                "press_object": self.get_presses(strike[3]),
            }
            series.append(step)

        return series

    
    def pass_strike_meshes(self, id: str) -> "list[dict[str,object]]":
        """
        Returns all strikes associated with series

        :param [id]: The id of the series you want to retrieve
        :return: list of dictionaries where each in list represents a strike
        """
        self.ensure_connection()
        # Get all series
        if(id != ""):
            query = f"SELECT position, rotation, press_id, result FROM strike WHERE \
                series_id = '{id}' ORDER BY step_number"
        else:
            query = f"SELECT position, rotation, press_id, result FROM strike ORDER BY step_number"
        cur = self.conn.cursor()
        cur.execute(query)
        result = cur.fetchall()
        series = []
        for strike in result:

            step = {
                # JSON requires double quotes
                # db will sometimes save as single quotes causing code to crash
                # "result": str(strike[0].replace("'", '"')),
                "translation": list(map(float, json.loads(strike[0]))),
                "rotation": list(map(float, json.loads(strike[1]))),
                "press_object": self.get_presses(strike[2]),

            }
            series.append(step)

        return series
    
    def get_strikes_by_series(self, id: str) -> "list[dict[str,object]]":
    
    def get_series_info(self, id: str):
        """
        Returns the data associated with the series as a dictionary
        where keys are column names and values are query results
        """
        self.ensure_connection()
        query = f"SELECT * FROM part_series WHERE id = '{id}'"
        cur = self.conn.cursor()
        cur.execute(query)
        
        # Get column names from cursor description
        column_names = [desc[0] for desc in cur.description]
        
        # Fetch the result
        result = cur.fetchone()  # Assuming id is unique and returns only one row
        
        # If no result was found, return None
        if result is None:
            return None
        
        # Create a dictionary using column names as keys
        result_dict = dict(zip(column_names, result))
        
        return result_dict

    def pass_strike_series(self, id: str) -> "list[dict[str,object]]":
        """
        Returns all strikes associated with series

        :param [id]: The id of the series you want to retrieve
        :return: list of dictionaries where each in list represents a strike
        """
        
        self.ensure_connection()
        # Get all series
        if(id != ""):
            query = f"SELECT result, position, rotation, press_id FROM strike WHERE \
                series_id = '{id}' ORDER BY step_number"
        else:
            query = f"SELECT result, position, rotation, press_id FROM strike ORDER BY step_number"
        cur = self.conn.cursor()
        cur.execute(query)
        result = cur.fetchall()
        series = []
        for strike in result:

            step = {
                # JSON requires double quotes
                # db will sometimes save as single quotes causing code to crash
                "result": str(strike[0].replace("'", '"')),
                "translation": list(map(float, json.loads(strike[1]))),
                "rotation": list(map(float, json.loads(strike[2]))),
                "press_object": self.get_presses(strike[3]),
            }
            series.append(step)

        return series

    
    def pass_strike_meshes(self, id: str) -> "list[dict[str,object]]":
        """
        Returns all strikes associated with series

        :param [id]: The id of the series you want to retrieve
        :return: list of dictionaries where each in list represents a strike
        """
        self.ensure_connection()
        # Get all series
        if(id != ""):
            query = f"SELECT position, rotation, press_id, result FROM strike WHERE \
                series_id = '{id}' ORDER BY step_number"
        else:
            query = f"SELECT position, rotation, press_id, result FROM strike ORDER BY step_number"
        cur = self.conn.cursor()
        cur.execute(query)
        result = cur.fetchall()
        series = []
        for strike in result:

            step = {
                # JSON requires double quotes
                # db will sometimes save as single quotes causing code to crash
                # "result": str(strike[0].replace("'", '"')),
                "translation": list(map(float, json.loads(strike[0]))),
                "rotation": list(map(float, json.loads(strike[1]))),
                "press_object": self.get_presses(strike[2]),

            }
            series.append(step)

        return series
    
    def get_strikes_by_series(self, id: str) -> "list[dict[str,object]]":
        """
        Returns all strikes associated with series

        :param [id]: The id of the series you want to retrieve
        :return: list of dictionaries where each in list represents a strike
        """
        self.ensure_connection()
        self.ensure_connection()
        # Get all series
        if(id != ""):
            print(id)
            query = f"SELECT result, position, rotation, press_id FROM strike WHERE \
                series_id = '{id}' ORDER BY step_number"
        else:
            query = f"SELECT result, position, rotation, press_id FROM strike ORDER BY step_number"
        if(id != ""):
            print(id)
            query = f"SELECT result, position, rotation, press_id FROM strike WHERE \
                series_id = '{id}' ORDER BY step_number"
        else:
            query = f"SELECT result, position, rotation, press_id FROM strike ORDER BY step_number"
        cur = self.conn.cursor()
        cur.execute(query)
        result = cur.fetchall()
        series = []
        for strike in result:

            step = {
                # JSON requires double quotes
                # db will sometimes save as single quotes causing code to crash
                "result": str(strike[0].replace("'", '"')),
                "translation": list(map(float, json.loads(strike[1]))),
                "rotation": list(map(float, json.loads(strike[2]))),
                "press_object": self.get_presses(strike[3]),
            }
            series.append(step)

        return series
    
    def get_lastn_series(self, n=10, min_strikes=25):
        """
        Retrieves the n most recent series that have at least min_strikes associated with them.
        
        :param n: Maximum number of series to retrieve (default: 10)
                    If fewer than n series meet the criteria, all matching series are returned
        :param min_strikes: Minimum number of strikes required (default: 25)
        :return: List of series IDs that meet the criteria, ordered by most recent first
        """
        self.ensure_connection()
        
        query = """
        SELECT ps.id 
        FROM part_series ps
        JOIN (
            SELECT series_id, COUNT(*) as strike_count
            FROM strike
            GROUP BY series_id
            HAVING COUNT(*) >= ?
        ) s ON ps.id = s.series_id
        ORDER BY ps.time_start DESC
        LIMIT ?
        """
        
        cur = self.conn.cursor()
        cur.execute(query, (min_strikes, n))
        result = cur.fetchall()
        
        # Extract series IDs from the result
        series_ids = [row[0] for row in result]
        
        # Note: If fewer than n series meet the criteria, only those available are returned
        return series_ids
      
    
    def get_lastn_series(self, n=10, min_strikes=25):
        """
        Retrieves the n most recent series that have at least min_strikes associated with them.
        
        :param n: Maximum number of series to retrieve (default: 10)
                    If fewer than n series meet the criteria, all matching series are returned
        :param min_strikes: Minimum number of strikes required (default: 25)
        :return: List of series IDs that meet the criteria, ordered by most recent first
        """
        self.ensure_connection()
        
        query = """
        SELECT ps.id 
        FROM part_series ps
        JOIN (
            SELECT series_id, COUNT(*) as strike_count
            FROM strike
            GROUP BY series_id
            HAVING COUNT(*) >= ?
        ) s ON ps.id = s.series_id
        ORDER BY ps.time_start DESC
        LIMIT ?
        """
        
        cur = self.conn.cursor()
        cur.execute(query, (min_strikes, n))
        result = cur.fetchall()
        
        # Extract series IDs from the result
        series_ids = [row[0] for row in result]
        
        # Note: If fewer than n series meet the criteria, only those available are returned
        return series_ids
      
    def get_series_ids(self):
        """
        Returns a list of all series ids available in the database
        :return: List of ids
        """
        # Get all series ids
        self.ensure_connection()
        query = "SELECT series_id FROM strike"

        self.ensure_connection()
        query = "SELECT series_id FROM strike"

        cur = self.conn.cursor()
        cur.execute(query)
        result = cur.fetchall()
        series_ids = []
        for id in result:
            series_ids.append(id[0])
        return series_ids


    def remove_empty_series(self):


    def remove_empty_series(self):

        """
        Removes all series with no associated strikes
        """
        query = "DELETE FROM part_series WHERE id NOT IN (SELECT DISTINCT series_id FROM strike)"
        cur = self.conn.cursor()
        cur.execute(query)
        self.conn.commit()

    
    def remove_empty_strikes(self):
        """
        Removes all strikes that have either empty vertices list or empty steps list
        """
        query = "DELETE FROM strike WHERE JSON_EXTRACT(result, '$.Vertices') = '[]' OR JSON_EXTRACT(result, '$.Steps') = '[]'"
        cur = self.conn.cursor()
        cur.execute(query)
        self.conn.commit()


    
    def remove_empty_strikes(self):
        """
        Removes all strikes that have either empty vertices list or empty steps list
        """
        query = "DELETE FROM strike WHERE JSON_EXTRACT(result, '$.Vertices') = '[]' OR JSON_EXTRACT(result, '$.Steps') = '[]'"
        cur = self.conn.cursor()
        cur.execute(query)
        self.conn.commit()


    def remove_series(self, series_id):
        query = "DELETE FROM part_series WHERE id = ?"
        cur = self.conn.cursor()
        cur.execute(query, (series_id,))
        self.conn.commit()
    
    def remove_series_outside_timerange(self, start_time, end_time):
        """
        Removes all series that are outside the specified timerange.
        
        :param start_time: The start of the timerange (timestamp format matching database)
        :param end_time: The end of the timerange (timestamp format matching database)
        :return: Number of series removed
        """
        self.ensure_connection()
        
        # First, get count of series to be deleted for return value
        count_query = """
            SELECT COUNT(*) 
            FROM part_series 
            WHERE time_start < ? OR time_start > ?
        """
        
        cur = self.conn.cursor()
        cur.execute(count_query, (start_time, end_time))
        count_result = cur.fetchone()[0]
        
        # Then delete the series outside the timerange
        delete_query = """
            DELETE FROM part_series 
            WHERE time_start < ? OR time_start > ?
        """
        
        cur.execute(delete_query, (start_time, end_time))
        self.conn.commit()
        
        return count_result

    def ensure_connection(self):
        """Ensure the database connection is active and valid"""
        try:
            # Simple query to test if connection is alive
            self.conn.execute("SELECT 1")
        except (sqlite3.Error, sqlite3.ProgrammingError, AttributeError):
            # Connection is closed, invalid, or never existed
            print("Reconnecting to database...")
            
            # Store the original initialization parameters if we have them
            if not hasattr(self, '_db_path'):
                # First time calling ensure_connection, save the parameters
                self._db_path = getattr(self, 'db_path', None)
                self._database_name = getattr(self, 'database_name', "database")
            
            # Recreate the connection using stored parameters
            if self._db_path is not None:
                self.conn = sqlite3.connect(self._db_path, check_same_thread=False)
            else:
                # Use glob to find the database file
                file_pattern = f"**/jax_forge/data_storage/{self._database_name}.db"
                files = glob.glob(file_pattern, recursive=True)
                if not files:
                    raise FileNotFoundError(f"Database file not found: {file_pattern}")
                self.conn = sqlite3.connect(files[0], check_same_thread=False)
            
            # Current state may be invalid after reconnection, so preserve series info
            self.current_series = getattr(self, 'current_series', None)
            self.current_step = getattr(self, 'current_step', 0)
    
    def close(self):
        """Close the database connection"""
        if hasattr(self, 'conn') and self.conn:
            self.conn.close()


if __name__ == "__main__":
    # path = "/local/scratch/coding_projects/jax-forgeRL/logs/crossq_03-30-2025/crossq_03-30-2025-database_backup.db"
    db_path = get_jaxforge_root() / "data_storage" / "safe_stock_cogging2.db"
    db_path = "/local/scratch/coding_projects/jax-forgeRL/logs/crossq_prefactor-04-13-2025/crossq_prefactor-04-13-2025-database_backup.db"
    db = DBMS(db_path=db_path,new=False)
    db.remove_empty_series()
    db.remove_empty_strikes()
    # for series in db.get_series_ids():
    #     print(series, len(db.get_strikes_by_series(series)))
    # db.create_backup(timestamp=False)

    # Note requires series to already be in the database
    # Try running the cogging example first
    # series_ids = db.get_series_ids()
    # print(series_ids)
    # strikes = db.get_strikes_by_series(id="444896cc-cb15-4f52-b806-afab77dfd7c6")
    # print(strikes)

    db.remove_series_outside_timerange(start_time="2025-04-19T00:00:00",end_time="2025-04-23T23:59:59")

