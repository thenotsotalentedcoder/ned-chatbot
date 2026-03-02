"""
Knowledge graph for CSIT RAG system using NetworkX.
Maintains concept relationships and supports graph-enhanced retrieval.
"""

import networkx as nx
import json
import logging
from typing import Dict, List, Any, Optional, Tuple
from pathlib import Path
from dataclasses import dataclass, asdict

logger = logging.getLogger(__name__)

@dataclass
class GraphNode:
    """Represents a node in the knowledge graph."""
    node_id: str
    concept: str
    category: str  # 'program', 'career', 'emotional', 'practical'
    weight: float
    metadata: Dict[str, Any]

@dataclass 
class GraphEdge:
    """Represents an edge in the knowledge graph."""
    source: str
    target: str
    relationship_type: str  # 'hierarchical', 'causal', 'comparative', 'emotional'
    strength: float
    bidirectional: bool

class KnowledgeGraph:
    """NetworkX-based knowledge graph for educational domain."""
    
    def __init__(self, graph_file: Optional[str] = None):
        self.graph = nx.Graph()
        self.graph_file = graph_file
        self._initialize_educational_graph()
        
        if graph_file and Path(graph_file).exists():
            self.load_graph(graph_file)
    
    def _initialize_educational_graph(self):
        """Initialize the knowledge graph with educational domain concepts."""
        logger.info("Initializing educational knowledge graph")
        
        # Define core nodes
        nodes_data = [
            # Programs
            GraphNode("BCIT", "BCIT", "program", 1.0, {"full_name": "Computer Science"}),
            GraphNode("SE", "SE", "program", 1.0, {"full_name": "Software Engineering"}),
            GraphNode("CIS", "CIS", "program", 1.0, {"full_name": "Computer Engineering"}),
            
            # Academic aspects
            GraphNode("theory", "theoretical learning", "practical", 0.8, {"importance": "high"}),
            GraphNode("practical", "hands-on learning", "practical", 0.9, {"importance": "high"}),
            GraphNode("curriculum", "course structure", "practical", 0.7, {"scope": "broad"}),
            GraphNode("labs", "laboratory work", "practical", 0.8, {"hands_on": True}),
            
            # Career outcomes
            GraphNode("career_prospects", "job opportunities", "career", 0.9, {"priority": "high"}),
            GraphNode("salary", "compensation", "career", 0.8, {"measurable": True}),
            GraphNode("job_market", "employment market", "career", 0.7, {"dynamic": True}),
            GraphNode("companies", "employers", "career", 0.8, {"specific": True}),
            GraphNode("software_dev", "software development", "career", 0.9, {"role_type": "technical"}),
            GraphNode("data_science", "data science", "career", 0.8, {"role_type": "analytical"}),
            
            # Emotional aspects
            GraphNode("anxiety", "student anxiety", "emotional", 0.7, {"negative": True}),
            GraphNode("worry", "concerns", "emotional", 0.6, {"negative": True}),
            GraphNode("confidence", "self-assurance", "emotional", 0.8, {"positive": True}),
            GraphNode("confusion", "uncertainty", "emotional", 0.5, {"neutral": True}),
            
            # Misconceptions
            GraphNode("theory_myth", "theoretical only myth", "emotional", 0.6, {"misconception": True}),
            GraphNode("job_readiness", "industry preparation", "career", 0.9, {"outcome": True}),
            
            # Admissions
            GraphNode("admissions", "admission process", "practical", 0.8, {"process": True}),
            GraphNode("merit", "merit requirements", "practical", 0.7, {"quantitative": True}),
        ]
        
        # Add nodes to graph
        for node_data in nodes_data:
            self.add_node(node_data)
        
        # Define relationships
        relationships = [
            # Program to aspects
            GraphEdge("BCIT", "theory", "hierarchical", 0.8, True),
            GraphEdge("BCIT", "practical", "hierarchical", 0.7, True),
            GraphEdge("SE", "practical", "hierarchical", 0.9, True),
            GraphEdge("CIS", "practical", "hierarchical", 0.8, True),
            
            # Theory-practice relationship
            GraphEdge("theory", "practical", "causal", 0.6, True),
            GraphEdge("practical", "job_readiness", "causal", 0.9, False),
            
            # Career connections
            GraphEdge("BCIT", "career_prospects", "causal", 0.8, False),
            GraphEdge("SE", "career_prospects", "causal", 0.8, False),
            GraphEdge("CIS", "career_prospects", "causal", 0.8, False),
            GraphEdge("career_prospects", "salary", "hierarchical", 0.9, False),
            GraphEdge("career_prospects", "job_market", "hierarchical", 0.7, False),
            GraphEdge("career_prospects", "companies", "hierarchical", 0.8, False),
            
            # Specific career paths
            GraphEdge("BCIT", "software_dev", "causal", 0.8, False),
            GraphEdge("BCIT", "data_science", "causal", 0.7, False),
            GraphEdge("SE", "software_dev", "causal", 0.9, False),
            
            # Emotional connections
            GraphEdge("theory_myth", "anxiety", "causal", 0.8, False),
            GraphEdge("anxiety", "worry", "emotional", 0.7, True),
            GraphEdge("practical", "confidence", "causal", 0.8, False),
            GraphEdge("job_readiness", "confidence", "causal", 0.9, False),
            
            # Misconception addressing
            GraphEdge("theory_myth", "BCIT", "comparative", 0.9, False),
            GraphEdge("practical", "theory_myth", "resolves", 0.9, False),
            
            # Program comparisons
            GraphEdge("BCIT", "SE", "comparative", 0.9, True),
            GraphEdge("BCIT", "CIS", "comparative", 0.8, True),
            GraphEdge("SE", "CIS", "comparative", 0.7, True),
            
            # Admissions
            GraphEdge("admissions", "BCIT", "hierarchical", 0.8, False),
            GraphEdge("admissions", "SE", "hierarchical", 0.8, False),
            GraphEdge("admissions", "CIS", "hierarchical", 0.8, False),
            GraphEdge("merit", "admissions", "hierarchical", 0.9, False),
        ]
        
        # Add edges to graph
        for edge_data in relationships:
            self.add_edge(edge_data)
        
        logger.info(f"Knowledge graph initialized with {len(self.graph.nodes)} nodes and {len(self.graph.edges)} edges")
    
    def add_node(self, node_data: GraphNode):
        """Add a node to the knowledge graph."""
        self.graph.add_node(
            node_data.node_id,
            concept=node_data.concept,
            category=node_data.category,
            weight=node_data.weight,
            metadata=node_data.metadata
        )
    
    def add_edge(self, edge_data: GraphEdge):
        """Add an edge to the knowledge graph."""
        self.graph.add_edge(
            edge_data.source,
            edge_data.target,
            relationship_type=edge_data.relationship_type,
            strength=edge_data.strength,
            bidirectional=edge_data.bidirectional
        )
    
    def get_related_concepts(self, concept_id: str, max_distance: int = 2) -> List[Tuple[str, float, int]]:
        """Get concepts related to a given concept within max_distance."""
        if concept_id not in self.graph:
            return []
        
        related = []
        
        try:
            # Use NetworkX to find shortest paths
            paths = nx.single_source_shortest_path_length(self.graph, concept_id, cutoff=max_distance)
            
            for target, distance in paths.items():
                if target != concept_id and distance <= max_distance:
                    # Calculate relationship strength based on distance
                    base_strength = self.graph.nodes[target].get('weight', 0.5)
                    distance_penalty = 1.0 / (distance + 1)
                    final_strength = base_strength * distance_penalty
                    
                    related.append((target, final_strength, distance))
            
            # Sort by strength
            related.sort(key=lambda x: x[1], reverse=True)
            return related
            
        except Exception as e:
            logger.error(f"Error getting related concepts for {concept_id}: {e}")
            return []
    
    def get_concept_path(self, source: str, target: str) -> Optional[List[str]]:
        """Get the shortest path between two concepts."""
        try:
            if source in self.graph and target in self.graph:
                return nx.shortest_path(self.graph, source, target)
        except nx.NetworkXNoPath:
            logger.debug(f"No path found between {source} and {target}")
        except Exception as e:
            logger.error(f"Error finding path between {source} and {target}: {e}")
        
        return None
    
    def get_concept_neighbors(self, concept_id: str) -> List[Dict[str, Any]]:
        """Get direct neighbors of a concept."""
        if concept_id not in self.graph:
            return []
        
        neighbors = []
        for neighbor in self.graph.neighbors(concept_id):
            edge_data = self.graph.edges[concept_id, neighbor]
            node_data = self.graph.nodes[neighbor]
            
            neighbors.append({
                'concept_id': neighbor,
                'concept': node_data.get('concept', neighbor),
                'category': node_data.get('category', 'unknown'),
                'weight': node_data.get('weight', 0.5),
                'relationship_type': edge_data.get('relationship_type', 'related'),
                'strength': edge_data.get('strength', 0.5)
            })
        
        # Sort by relationship strength
        neighbors.sort(key=lambda x: x['strength'], reverse=True)
        return neighbors
    
    def update_node_weight(self, concept_id: str, new_weight: float):
        """Update the weight of a node (for learning/adaptation)."""
        if concept_id in self.graph:
            self.graph.nodes[concept_id]['weight'] = new_weight
    
    def update_edge_strength(self, source: str, target: str, new_strength: float):
        """Update the strength of an edge (for learning/adaptation)."""
        if self.graph.has_edge(source, target):
            self.graph.edges[source, target]['strength'] = new_strength
    
    def get_concepts_by_category(self, category: str) -> List[str]:
        """Get all concepts belonging to a specific category."""
        return [
            node_id for node_id, data in self.graph.nodes(data=True)
            if data.get('category') == category
        ]
    
    def save_graph(self, file_path: str):
        """Save the knowledge graph to a file."""
        try:
            graph_data = {
                'nodes': [
                    {
                        'id': node_id,
                        'concept': data.get('concept', node_id),
                        'category': data.get('category', 'unknown'),
                        'weight': data.get('weight', 0.5),
                        'metadata': data.get('metadata', {})
                    }
                    for node_id, data in self.graph.nodes(data=True)
                ],
                'edges': [
                    {
                        'source': source,
                        'target': target,
                        'relationship_type': data.get('relationship_type', 'related'),
                        'strength': data.get('strength', 0.5),
                        'bidirectional': data.get('bidirectional', True)
                    }
                    for source, target, data in self.graph.edges(data=True)
                ]
            }
            
            with open(file_path, 'w') as f:
                json.dump(graph_data, f, indent=2)
            
            logger.info(f"Knowledge graph saved to {file_path}")
            
        except Exception as e:
            logger.error(f"Error saving knowledge graph: {e}")
    
    def load_graph(self, file_path: str):
        """Load the knowledge graph from a file."""
        try:
            with open(file_path, 'r') as f:
                graph_data = json.load(f)
            
            # Clear existing graph
            self.graph.clear()
            
            # Load nodes
            for node_data in graph_data.get('nodes', []):
                self.graph.add_node(
                    node_data['id'],
                    concept=node_data.get('concept', node_data['id']),
                    category=node_data.get('category', 'unknown'),
                    weight=node_data.get('weight', 0.5),
                    metadata=node_data.get('metadata', {})
                )
            
            # Load edges
            for edge_data in graph_data.get('edges', []):
                self.graph.add_edge(
                    edge_data['source'],
                    edge_data['target'],
                    relationship_type=edge_data.get('relationship_type', 'related'),
                    strength=edge_data.get('strength', 0.5),
                    bidirectional=edge_data.get('bidirectional', True)
                )
            
            logger.info(f"Knowledge graph loaded from {file_path}")
            
        except Exception as e:
            logger.error(f"Error loading knowledge graph: {e}")
    
    def get_graph_statistics(self) -> Dict[str, Any]:
        """Get statistics about the knowledge graph."""
        stats = {
            'total_nodes': len(self.graph.nodes),
            'total_edges': len(self.graph.edges),
            'categories': {},
            'relationship_types': {},
            'average_degree': 0,
            'connected_components': nx.number_connected_components(self.graph)
        }
        
        # Count nodes by category
        for node_id, data in self.graph.nodes(data=True):
            category = data.get('category', 'unknown')
            stats['categories'][category] = stats['categories'].get(category, 0) + 1
        
        # Count edges by relationship type
        for source, target, data in self.graph.edges(data=True):
            rel_type = data.get('relationship_type', 'unknown')
            stats['relationship_types'][rel_type] = stats['relationship_types'].get(rel_type, 0) + 1
        
        # Calculate average degree
        if len(self.graph.nodes) > 0:
            stats['average_degree'] = sum(dict(self.graph.degree()).values()) / len(self.graph.nodes)
        
        return stats