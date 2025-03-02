from jax_forge.lib.press_info import PressInfo
import uuid
import sqlite3
import glob
import json


class DBMS:
    def __init__(self, db_path=None, database_name="database"):
        # Store original parameters for reconnection
        self._db_path = db_path
        self._database_name = database_name
    
        if db_path is not None:
            self.current_series = None
            self.conn = sqlite3.connect(db_path, check_same_thread=False)
        else:
            file_pattern = f"**/jax_forge/data_storage/{database_name}.db"
            files = glob.glob(file_pattern, recursive=True)
            self.current_series = None
            if not files:
                raise FileNotFoundError(f"Database file not found: {file_pattern}")
            self.conn = sqlite3.connect(files[0], check_same_thread=False)

    def __del__(self):
        self.close()
        print("Database connection closed.")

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
        print("getting target mesh with id ", mesh_id)
        # Get mesh data from the database
        query = f"SELECT mesh_definition FROM target_meshes WHERE id = {mesh_id}"
        cur = self.conn.cursor()
        cur.execute(query)
        mesh = cur.fetchone()
        return mesh[0]

    def get_presses(self, press_id: int) -> "PressInfo":
        
        self.ensure_connection()
        # Get hammer data from the database
        query = f"SELECT * FROM press_info WHERE id = {press_id}"
        cur = self.conn.cursor()
        cur.execute(query)
        press = cur.fetchone()

        press = PressInfo(press[1], press[2], press[3], json.loads(press[4]))
        return press

    def record_action(
        self,
        position: "list[int]",
        rotation: "list[int]",
        result: "dict[str,object]",
        press_id: int,
        current_series=None,
        current_step=None,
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
            self.current_step += 1  # Increment step counter
            current_series = self.current_series
            current_step = self.current_step
        query = f"INSERT INTO strike (position, rotation, result, step_number, series_id, press_id)\
                VALUES ('{json.dumps(position)}', '{json.dumps(rotation)}', '{json.dumps(result)}', \
                '{current_step}', '{current_series}', {press_id})"
        cur = self.conn.cursor()
        cur.execute(query)
        self.conn.commit()
        return True

    def start_series(self, part_id: str, start_mesh: dict, target_mesh_id: int) -> bool:
        """
        Creates a new series in the database.
        All strikes will be associated with this series until start_series or swap_series is called

        :param [part_id]: A GUID (UUIDv4) that uniquely identified this series
        :param [start_mesh]: JSON representation of the mesh
        :param [target_mesh_id]: ID corresponding to target mesh in the database (0 if none)
        """
        if part_id is None:
            part_id = str(uuid.uuid4())
            self.current_series = part_id
        # check if series exists
        query = f"SELECT count(*) FROM part_series WHERE id = '{part_id}'"
        cur = self.conn.cursor()
        cur.execute(query)
        if cur.fetchone()[0] > 0:
            self.swap_series(part_id)
            return False
        # Record the start of a series in the database
        self.current_series = part_id
        self.current_step = 0  # Reset step counter
        query = f"INSERT INTO part_series (id, start_mesh, target_mesh_id) VALUES \
            ('{self.current_series}','{start_mesh}', {target_mesh_id})"
        cur = self.conn.cursor()
        cur.execute(query)
        self.conn.commit()
        return True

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

    def get_series(self, id: str) -> "list[dict[str,object]]":
        """
        Returns all strikes associated with series

        :param [id]: The id of the series you want to retrieve
        :return: list of dictionaries where each in list represents a strike
        """
        self.ensure_connection()
        # Get all series
        query = f"SELECT result, position, rotation, press_id FROM strike WHERE \
            series_id = '{id}' ORDER BY step_number"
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

    def get_series_ids(self):
        """
        Returns a list of all series ids available in the database
        :return: List of ids
        """
        # Get all series ids
        self.ensure_connection()
        query = "SELECT id FROM part_series"
        cur = self.conn.cursor()
        cur.execute(query)
        result = cur.fetchall()
        series_ids = []
        for id in result:
            series_ids.append(id[0])
        return series_ids

    def remove_empty(self):
        """
        Removes all series with no associated strikes
        """
        query = "DELETE FROM part_series WHERE id NOT IN (SELECT DISTINCT series_id FROM strike)"
        cur = self.conn.cursor()
        cur.execute(query)
        self.conn.commit()

    def remove_series(self, series_id):
        query = "DELETE FROM part_series WHERE id = ?"
        cur = self.conn.cursor()
        cur.execute(query, (series_id,))
        self.conn.commit()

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
    db = DBMS()
    # Note requires series to already be in the database
    # Try running the cogging example first
    series_ids = db.get_series_ids()
    print(series_ids)
    strikes = db.get_series(id="444896cc-cb15-4f52-b806-afab77dfd7c6")
    print(strikes)


